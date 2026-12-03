# SPDX-License-Identifier: GPL-3.0-or-later
"""Patch a private MESA ``26.4.1`` tree with opt-in phase-tap instrumentation.

Emits structured one-line IEEE-754 hexadecimal records matching FlexMESA's
``crates/flexmesa-star/src/phase_tap.rs`` whenever the environment variable
``FLEXMESA_PHASE_TAP`` names an output file. Adds output only: when
``FLEXMESA_PHASE_TAP`` is unset or empty, an initialized guard returns
immediately with no allocations, formatting, or control-flow changes.

Patched targets inside a private MESA ``26.4.1`` overlay:

* ``star/private/star_utils.f90``: shared tap runtime (env parsing,
  rotate-left-1 XOR digests, ``Z16.16`` formatters, boundary/zone writers).
* ``star/job/run_star_support.f90``: emit ``RUN`` once per ``run1_star``
  process.
* ``star/private/adjust_mesh.f90``: ``REMESH_ENTER``, ``REMESH_PLAN``, and
  ``REMESH_EXIT``.
* ``star/private/mesh_adjust.f90``: ``REMESH_SUB`` (``post_lnr_lnd``,
  ``post_vel``, ``post_comp_rot``, ``post_lnt``).
* ``star/private/adjust_mesh_split_merge.f90``: ``AMR_ENTER``, ``AMR_SPLIT``,
  ``AMR_MERGE``, and ``AMR_EXIT``.
* ``star/private/relax.f90``: ``RELAX_ENTER`` / ``RELAX_EXIT`` on ported
  relaxation routines and ``RELAX_SUB`` checkpoints inside
  ``do_internal_evolve`` (``before_evolve``, ``step_done``, ``end_pre_restore``,
  ``end_post_restore``).
* ``star/private/remove_shells.f90``: ``star_cut`` sub-stage taps in
  ``do_relax_to_star_cut`` (``cut_pre``, ``cut_zams_net``, ``cut_post_comp``,
  ``cut_post_jrot``, ``cut_post_entropy``, ``cut_post_restore``).

Usage::

    python phase_tap_patch.py <mesa-overlay-dir>
"""

from __future__ import annotations

import pathlib
import sys

MARKER = "FLEXMESA_PHASE_TAP"

STAR_UTILS_PUBLIC = """\
      public :: set_zero_alpha_rti
      public :: fm_phase_tap_begin_run
      public :: fm_phase_tap_relax_enter
      public :: fm_phase_tap_relax_exit
      public :: fm_phase_tap_relax_pop
      public :: fm_phase_tap_relax_sub
      public :: fm_phase_tap_relax_sub_current
      public :: fm_phase_tap_remesh_enter
      public :: fm_phase_tap_remesh_plan
      public :: fm_phase_tap_remesh_sub
      public :: fm_phase_tap_remesh_exit
      public :: fm_phase_tap_amr_enter
      public :: fm_phase_tap_amr_split
      public :: fm_phase_tap_amr_merge
      public :: fm_phase_tap_amr_stash_counts
      public :: fm_phase_tap_amr_exit"""

STAR_UTILS_STATE_AND_SUBS = """\
      logical, parameter :: mdb = .false.

      logical, save :: fm_tap_inited = .false.
      logical, save :: fm_tap_enabled = .false.
      logical, save :: fm_tap_run_written = .false.
      logical, save :: fm_tap_emit_relax = .true.
      logical, save :: fm_tap_emit_remesh = .true.
      logical, save :: fm_tap_emit_amr = .true.
      integer, save :: fm_tap_stage_target = 0
      integer, save :: fm_tap_current_stage = 0
      integer, save :: fm_tap_first_model = -1
      integer, save :: fm_tap_last_model = -1
      integer, save :: fm_tap_zone_mode = 1
      integer, save :: fm_tap_num_explicit = 0
      integer, save :: fm_tap_explicit_zones(256) = 0
      integer, save :: fm_tap_unit = -1
      integer(i8), save :: fm_tap_seq = 0_i8
      integer, save :: fm_tap_relax_depth = 0
      character(len=32), save :: fm_tap_relax_stack(16) = ''
      integer, save :: fm_tap_amr_nz_old = 0
      integer, save :: fm_tap_amr_num_split = 0
      integer, save :: fm_tap_amr_num_merge = 0

      contains"""

STAR_UTILS_PROCS = """\
      subroutine fm_tap_init()
         character(len=1024) :: fname, val, line
         integer :: stat, u, ios, n_runs
         logical :: ex
         integer(i8) :: fsize

         if (fm_tap_inited) return
         fm_tap_inited = .true.
         call get_environment_variable('FLEXMESA_PHASE_TAP', &
            fname, status=stat)
         if (stat /= 0 .or. len_trim(fname) == 0) then
            fm_tap_enabled = .false.
            return
         end if

         n_runs = 0
         inquire(file=trim(fname), exist=ex, size=fsize)
         if (ex) then
            open(newunit=u, file=trim(fname), status='old', &
               action='read', iostat=ios)
            if (ios == 0) then
               do
                  read(u, '(A)', iostat=ios) line
                  if (ios /= 0) exit
                  if (trim(line) == 'RUN') n_runs = n_runs + 1
               end do
               close(u)
            end if
         end if

         open(newunit=fm_tap_unit, file=trim(fname), status='unknown', &
            position='append', action='write', iostat=ios)
         if (ios /= 0) then
            fm_tap_enabled = .false.
            return
         end if
         if (.not. ex .or. fsize <= 0_i8) then
            write(fm_tap_unit, '(A)') '# phase_tap_format: 1'
         end if
         fm_tap_enabled = .true.
         fm_tap_current_stage = n_runs

         call get_environment_variable('FLEXMESA_PHASE_TAP_PHASES', &
            val, status=stat)
         if (stat == 0 .and. len_trim(val) > 0) then
            call fm_tap_parse_phases(trim(val))
         end if

         call get_environment_variable('FLEXMESA_PHASE_TAP_STAGE', &
            val, status=stat)
         if (stat == 0 .and. len_trim(val) > 0) then
            read(val, *, iostat=ios) fm_tap_stage_target
            if (ios /= 0) fm_tap_stage_target = 0
         end if

         call get_environment_variable('FLEXMESA_PHASE_TAP_FIRST', &
            val, status=stat)
         if (stat == 0 .and. len_trim(val) > 0) then
            read(val, *, iostat=ios) fm_tap_first_model
            if (ios /= 0) fm_tap_first_model = -1
         end if

         call get_environment_variable('FLEXMESA_PHASE_TAP_LAST', &
            val, status=stat)
         if (stat == 0 .and. len_trim(val) > 0) then
            read(val, *, iostat=ios) fm_tap_last_model
            if (ios /= 0) fm_tap_last_model = -1
         end if

         call get_environment_variable('FLEXMESA_PHASE_TAP_ZONES', &
            val, status=stat)
         if (stat == 0 .and. len_trim(val) > 0) then
            call fm_tap_parse_zones(trim(val))
         end if
      end subroutine fm_tap_init

      subroutine fm_tap_parse_phases(raw)
         character(len=*), intent(in) :: raw
         integer :: i, n, p1, p2
         character(len=32) :: tok
         fm_tap_emit_relax = .false.
         fm_tap_emit_remesh = .false.
         fm_tap_emit_amr = .false.
         n = len_trim(raw)
         p1 = 1
         do while (p1 <= n)
            p2 = index(raw(p1:n), ',')
            if (p2 == 0) then
               tok = adjustl(raw(p1:n))
               p1 = n + 1
            else
               tok = adjustl(raw(p1:p1+p2-2))
               p1 = p1 + p2
            end if
            do i = 1, len_trim(tok)
               if (tok(i:i) >= 'A' .and. tok(i:i) <= 'Z') then
                  tok(i:i) = achar(iachar(tok(i:i)) + 32)
               end if
            end do
            if (trim(tok) == 'relax') fm_tap_emit_relax = .true.
            if (trim(tok) == 'remesh') fm_tap_emit_remesh = .true.
            if (trim(tok) == 'amr') fm_tap_emit_amr = .true.
            if (trim(tok) == 'all') then
               fm_tap_emit_relax = .true.
               fm_tap_emit_remesh = .true.
               fm_tap_emit_amr = .true.
            end if
         end do
      end subroutine fm_tap_parse_phases

      subroutine fm_tap_parse_zones(raw)
         character(len=*), intent(in) :: raw
         integer :: i, n, p1, p2, ios, k
         character(len=32) :: tok
         character(len=len(raw)) :: low
         low = adjustl(raw)
         do i = 1, len_trim(low)
            if (low(i:i) >= 'A' .and. low(i:i) <= 'Z') then
               low(i:i) = achar(iachar(low(i:i)) + 32)
            end if
         end do
         fm_tap_num_explicit = 0
         if (trim(low) == 'default' .or. len_trim(low) == 0) then
            fm_tap_zone_mode = 1
            return
         end if
         if (trim(low) == 'none') then
            fm_tap_zone_mode = 0
            return
         end if
         if (trim(low) == 'all') then
            fm_tap_zone_mode = 2
            return
         end if
         fm_tap_zone_mode = 3
         n = len_trim(low)
         p1 = 1
         do while (p1 <= n .and. fm_tap_num_explicit < 256)
            p2 = index(low(p1:n), ',')
            if (p2 == 0) then
               tok = adjustl(low(p1:n))
               p1 = n + 1
            else
               tok = adjustl(low(p1:p1+p2-2))
               p1 = p1 + p2
            end if
            if (trim(tok) == 'nz' .or. trim(tok) == 'center') then
               fm_tap_num_explicit = fm_tap_num_explicit + 1
               fm_tap_explicit_zones(fm_tap_num_explicit) = -1
            else if (trim(tok) == 'mid') then
               fm_tap_num_explicit = fm_tap_num_explicit + 1
               fm_tap_explicit_zones(fm_tap_num_explicit) = -2
            else if (trim(tok) == 'surface') then
               fm_tap_num_explicit = fm_tap_num_explicit + 1
               fm_tap_explicit_zones(fm_tap_num_explicit) = 1
            else if (len_trim(tok) > 0) then
               read(tok, *, iostat=ios) k
               if (ios == 0 .and. k >= 1) then
                  fm_tap_num_explicit = fm_tap_num_explicit + 1
                  fm_tap_explicit_zones(fm_tap_num_explicit) = k
               end if
            end if
         end do
      end subroutine fm_tap_parse_zones

      subroutine fm_phase_tap_begin_run()
!$OMP CRITICAL(fm_phase_tap_lock)
         call fm_tap_init()
         if (fm_tap_enabled .and. .not. fm_tap_run_written) then
            fm_tap_run_written = .true.
            fm_tap_current_stage = fm_tap_current_stage + 1
            write(fm_tap_unit, '(A)') 'RUN'
            flush(fm_tap_unit)
         end if
!$OMP END CRITICAL(fm_phase_tap_lock)
      end subroutine fm_phase_tap_begin_run

      logical function fm_tap_should_emit(phase, model_number)
         character(len=*), intent(in) :: phase
         integer, intent(in) :: model_number
         integer :: st
         if (.not. fm_tap_inited) call fm_tap_init()
         if (.not. fm_tap_enabled) then
            fm_tap_should_emit = .false.
            return
         end if
         if (.not. fm_tap_run_written) then
            fm_tap_run_written = .true.
            fm_tap_current_stage = fm_tap_current_stage + 1
            write(fm_tap_unit, '(A)') 'RUN'
         end if
         fm_tap_should_emit = .false.
         if (phase == 'relax') then
            if (.not. fm_tap_emit_relax) return
         else if (phase == 'remesh') then
            if (.not. fm_tap_emit_remesh) return
         else if (phase == 'amr') then
            if (.not. fm_tap_emit_amr) return
         else
            return
         end if
         st = max(1, fm_tap_current_stage)
         if (fm_tap_stage_target > 0 .and. st /= fm_tap_stage_target) return
         if (fm_tap_first_model >= 0 .and. &
            model_number < fm_tap_first_model) return
         if (fm_tap_last_model >= 0 .and. &
            model_number > fm_tap_last_model) return
         fm_tap_should_emit = .true.
      end function fm_tap_should_emit

      integer(i8) function fm_tap_hash_real_ptr(flag, ptr, nz) result(h)
         logical, intent(in) :: flag
         real(dp), pointer, intent(in) :: ptr(:)
         integer, intent(in) :: nz
         integer :: k
         h = 0_i8
         if (.not. flag .or. nz <= 0) return
         if (.not. associated(ptr)) return
         if (size(ptr) < nz) return
         do k = 1, nz
            h = ieor(ishftc(h, 1), transfer(ptr(k), 0_i8))
         end do
      end function fm_tap_hash_real_ptr

      integer(i8) function fm_tap_hash_real_arr(arr, n) result(h)
         real(dp), intent(in) :: arr(:)
         integer, intent(in) :: n
         integer :: k, lim
         h = 0_i8
         lim = min(n, size(arr))
         do k = 1, lim
            h = ieor(ishftc(h, 1), transfer(arr(k), 0_i8))
         end do
      end function fm_tap_hash_real_arr

      integer(i8) function fm_tap_hash_int_arr(arr, n) result(h)
         integer, intent(in) :: arr(:)
         integer, intent(in) :: n
         integer :: k, lim
         h = 0_i8
         lim = min(n, size(arr))
         do k = 1, lim
            h = ieor(ishftc(h, 1), int(arr(k), i8))
         end do
      end function fm_tap_hash_int_arr

      integer(i8) function fm_tap_hash_xh_col( &
            s, flag, idx, fallback, use_fb, nz) result(h)
         type (star_info), pointer :: s
         logical, intent(in) :: flag, use_fb
         integer, intent(in) :: idx, nz
         real(dp), pointer, intent(in) :: fallback(:)
         integer :: k
         h = 0_i8
         if (.not. flag .or. nz <= 0) return
         if (idx > 0 .and. associated(s% xh)) then
            if (size(s% xh, 1) >= idx .and. size(s% xh, 2) >= nz) then
               do k = 1, nz
                  h = ieor(ishftc(h, 1), transfer(s% xh(idx, k), 0_i8))
               end do
               return
            end if
         end if
         if (use_fb .and. associated(fallback)) then
            if (size(fallback) >= nz) then
               do k = 1, nz
                  h = ieor(ishftc(h, 1), transfer(fallback(k), 0_i8))
               end do
            end if
         end if
      end function fm_tap_hash_xh_col

      integer(i8) function fm_tap_hash_xa(s, nz, species) result(h)
         type (star_info), pointer :: s
         integer, intent(in) :: nz, species
         integer :: k, j
         h = 0_i8
         if (nz <= 0 .or. species <= 0) return
         if (.not. associated(s% xa)) return
         if (size(s% xa, 1) < species .or. size(s% xa, 2) < nz) return
         do k = 1, nz
            do j = 1, species
               h = ieor(ishftc(h, 1), transfer(s% xa(j, k), 0_i8))
            end do
         end do
      end function fm_tap_hash_xa

      real(dp) function fm_tap_val_xh(s, flag, idx, fallback, k) result(v)
         type (star_info), pointer :: s
         logical, intent(in) :: flag
         integer, intent(in) :: idx, k
         real(dp), pointer, intent(in) :: fallback(:)
         v = 0d0
         if (.not. flag) return
         if (idx > 0 .and. associated(s% xh)) then
            if (size(s% xh, 1) >= idx .and. size(s% xh, 2) >= k) then
               v = s% xh(idx, k)
               return
            end if
         end if
         if (associated(fallback)) then
            if (size(fallback) >= k) v = fallback(k)
         end if
      end function fm_tap_val_xh

      subroutine fm_tap_collect_zones(nz, zones, nzones)
         integer, intent(in) :: nz
         integer, intent(out) :: zones(256), nzones
         integer :: i, k, j, key, tmp
         nzones = 0
         if (nz <= 0) return
         if (fm_tap_zone_mode == 0) return
         if (fm_tap_zone_mode == 1) then
            nzones = 1
            zones(1) = 1
            if (nz > 1) then
               nzones = 2
               zones(2) = nz
            end if
            return
         end if
         if (fm_tap_zone_mode == 2) then
            nzones = min(nz, 256)
            do k = 1, nzones
               zones(k) = k
            end do
            return
         end if
         do i = 1, fm_tap_num_explicit
            k = fm_tap_explicit_zones(i)
            if (k == -1) then
               k = nz
            else if (k == -2) then
               k = (nz + 1) / 2
            end if
            if (k < 1 .or. k > nz) cycle
            key = 0
            do j = 1, nzones
               if (zones(j) == k) then
                  key = 1
                  exit
               end if
            end do
            if (key == 0 .and. nzones < 256) then
               nzones = nzones + 1
               zones(nzones) = k
            end if
         end do
         do i = 2, nzones
            tmp = zones(i)
            j = i - 1
            do while (j >= 1 .and. zones(j) > tmp)
               zones(j + 1) = zones(j)
               j = j - 1
            end do
            zones(j + 1) = tmp
         end do
      end subroutine fm_tap_collect_zones

      subroutine fm_tap_emit_zones(tag, stage_tag, s)
         character(len=*), intent(in) :: tag, stage_tag
         type (star_info), pointer :: s
         integer :: zones(256), nzones, i, k, nz
         nz = s% nz
         if (fm_tap_zone_mode == 2 .and. nz > 256) then
            do k = 1, nz
               call fm_tap_emit_one_zone(tag, stage_tag, s, k)
            end do
            return
         end if
         call fm_tap_collect_zones(nz, zones, nzones)
         do i = 1, nzones
            call fm_tap_emit_one_zone(tag, stage_tag, s, zones(i))
         end do
      end subroutine fm_tap_emit_zones

      subroutine fm_tap_emit_one_zone(tag, stage_tag, s, k)
         character(len=*), intent(in) :: tag, stage_tag
         type (star_info), pointer :: s
         integer, intent(in) :: k
         real(dp) :: dq_v, lnd_v, lnt_v, lnr_v, lum_v, v_v, u_v, w_v, j_v, xa1
         dq_v = 0d0
         if (associated(s% dq) .and. size(s% dq) >= k) dq_v = s% dq(k)
         lnd_v = fm_tap_val_xh(s, .true., s% i_lnd, s% lnd, k)
         lnt_v = fm_tap_val_xh(s, .true., s% i_lnT, s% lnT, k)
         lnr_v = fm_tap_val_xh(s, .true., s% i_lnR, s% lnR, k)
         lum_v = fm_tap_val_xh(s, .true., s% i_lum, s% L, k)
         v_v = fm_tap_val_xh(s, s% v_flag, s% i_v, s% v, k)
         u_v = fm_tap_val_xh(s, s% u_flag, s% i_u, s% u, k)
         w_v = 0d0
         j_v = 0d0
         if (s% rotation_flag) then
            if (associated(s% omega) .and. size(s% omega) >= k) then
               w_v = s% omega(k)
            end if
            if (associated(s% j_rot) .and. size(s% j_rot) >= k) then
               j_v = s% j_rot(k)
            end if
         end if
         xa1 = 0d0
         if (s% species > 0 .and. associated(s% xa)) then
            if (size(s% xa, 2) >= k) xa1 = s% xa(1, k)
         end if
         fm_tap_seq = fm_tap_seq + 1_i8
         write(fm_tap_unit, &
            '(A,1X,I0,1X,I0,1X,A,1X,I0,1X,I0,1X,I0,10(1X,Z16.16))') &
            tag, s% id, fm_tap_seq, stage_tag, s% model_number, s% nz, k, &
            transfer(dq_v, 0_i8), transfer(lnd_v, 0_i8), &
            transfer(lnt_v, 0_i8), transfer(lnr_v, 0_i8), &
            transfer(lum_v, 0_i8), transfer(v_v, 0_i8), &
            transfer(u_v, 0_i8), transfer(w_v, 0_i8), &
            transfer(j_v, 0_i8), transfer(xa1, 0_i8)
      end subroutine fm_tap_emit_one_zone

      subroutine fm_tap_emit_relax_boundary(tag, kind, depth, s)
         character(len=*), intent(in) :: tag, kind
         integer, intent(in) :: depth
         type (star_info), pointer :: s
         integer :: nz, sp
         integer(i8) :: h_dq, h_lnd, h_lnt, h_lnr, h_lum, h_xa, h_w, h_j
         nz = s% nz
         sp = s% species
         h_dq = fm_tap_hash_real_ptr(.true., s% dq, nz)
         h_lnd = fm_tap_hash_xh_col(s, .true., s% i_lnd, s% lnd, .true., nz)
         h_lnt = fm_tap_hash_xh_col(s, .true., s% i_lnT, s% lnT, .true., nz)
         h_lnr = fm_tap_hash_xh_col(s, .true., s% i_lnR, s% lnR, .true., nz)
         h_lum = fm_tap_hash_xh_col(s, .true., s% i_lum, s% L, .true., nz)
         h_xa = fm_tap_hash_xa(s, nz, sp)
         h_w = fm_tap_hash_real_ptr(s% rotation_flag, s% omega, nz)
         h_j = fm_tap_hash_real_ptr(s% rotation_flag, s% j_rot, nz)
         fm_tap_seq = fm_tap_seq + 1_i8
         write(fm_tap_unit, &
            '(A,1X,I0,1X,I0,1X,A,1X,I0,1X,I0,1X,I0,1X,I0,17(1X,Z16.16))') &
            tag, s% id, fm_tap_seq, kind, depth, s% model_number, nz, sp, &
            transfer(s% mstar, 0_i8), transfer(s% xmstar, 0_i8), &
            transfer(s% M_center, 0_i8), transfer(s% R_center, 0_i8), &
            transfer(s% L_center, 0_i8), transfer(s% v_center, 0_i8), &
            transfer(s% dt_next, 0_i8), transfer(s% time, 0_i8), &
            transfer(s% tau_factor, 0_i8), &
            h_dq, h_lnd, h_lnt, h_lnr, h_lum, h_xa, h_w, h_j
         call fm_tap_emit_zones('RELAX_ZONE', tag, s)
         flush(fm_tap_unit)
      end subroutine fm_tap_emit_relax_boundary

      subroutine fm_phase_tap_relax_enter(s, kind)
         type (star_info), pointer :: s
         character(len=*), intent(in) :: kind
         integer :: depth
         if (fm_tap_inited .and. .not. fm_tap_enabled) return
!$OMP CRITICAL(fm_phase_tap_lock)
         if (.not. fm_tap_inited) call fm_tap_init()
         if (fm_tap_enabled) then
            if (fm_tap_relax_depth < 16) then
               fm_tap_relax_depth = fm_tap_relax_depth + 1
               fm_tap_relax_stack(fm_tap_relax_depth) = kind
            end if
            depth = fm_tap_relax_depth
            if (fm_tap_should_emit('relax', s% model_number)) then
               call fm_tap_emit_relax_boundary('RELAX_ENTER', kind, depth, s)
            end if
         end if
!$OMP END CRITICAL(fm_phase_tap_lock)
      end subroutine fm_phase_tap_relax_enter

      subroutine fm_phase_tap_relax_exit(s, kind)
         type (star_info), pointer :: s
         character(len=*), intent(in) :: kind
         integer :: depth
         if (fm_tap_inited .and. .not. fm_tap_enabled) return
!$OMP CRITICAL(fm_phase_tap_lock)
         if (fm_tap_enabled) then
            depth = max(1, fm_tap_relax_depth)
            if (fm_tap_should_emit('relax', s% model_number)) then
               call fm_tap_emit_relax_boundary('RELAX_EXIT', kind, depth, s)
            end if
            if (fm_tap_relax_depth > 0) then
               fm_tap_relax_depth = fm_tap_relax_depth - 1
            end if
         end if
!$OMP END CRITICAL(fm_phase_tap_lock)
      end subroutine fm_phase_tap_relax_exit

      subroutine fm_phase_tap_relax_pop()
         if (fm_tap_inited .and. .not. fm_tap_enabled) return
!$OMP CRITICAL(fm_phase_tap_lock)
         if (fm_tap_enabled .and. fm_tap_relax_depth > 0) then
            fm_tap_relax_depth = fm_tap_relax_depth - 1
         end if
!$OMP END CRITICAL(fm_phase_tap_lock)
      end subroutine fm_phase_tap_relax_pop

      subroutine fm_phase_tap_relax_sub(s, kind, substage)
         type (star_info), pointer :: s
         character(len=*), intent(in) :: kind, substage
         integer :: nz, sp, depth
         integer(i8) :: h_dq, h_lnd, h_lnt, h_lnr, h_lum, h_xa, h_w, h_j
         if (fm_tap_inited .and. .not. fm_tap_enabled) return
!$OMP CRITICAL(fm_phase_tap_lock)
         if (fm_tap_should_emit('relax', s% model_number)) then
            nz = s% nz
            sp = s% species
            depth = max(1, fm_tap_relax_depth)
            h_dq = fm_tap_hash_real_ptr(.true., s% dq, nz)
            h_lnd = fm_tap_hash_xh_col(s, .true., s% i_lnd, s% lnd, .true., nz)
            h_lnt = fm_tap_hash_xh_col(s, .true., s% i_lnT, s% lnT, .true., nz)
            h_lnr = fm_tap_hash_xh_col(s, .true., s% i_lnR, s% lnR, .true., nz)
            h_lum = fm_tap_hash_xh_col(s, .true., s% i_lum, s% L, .true., nz)
            h_xa = fm_tap_hash_xa(s, nz, sp)
            h_w = fm_tap_hash_real_ptr(s% rotation_flag, s% omega, nz)
            h_j = fm_tap_hash_real_ptr(s% rotation_flag, s% j_rot, nz)
            fm_tap_seq = fm_tap_seq + 1_i8
            write(fm_tap_unit, &
               '(A,1X,I0,1X,I0,1X,A,1X,A,1X,I0,1X,I0,1X,I0,16(1X,Z16.16))') &
               'RELAX_SUB', s% id, fm_tap_seq, kind, substage, depth, &
               s% model_number, nz, &
               transfer(s% mstar, 0_i8), transfer(s% xmstar, 0_i8), &
               transfer(s% M_center, 0_i8), transfer(s% R_center, 0_i8), &
               transfer(s% L_center, 0_i8), transfer(s% dt_next, 0_i8), &
               transfer(s% time, 0_i8), transfer(s% tau_factor, 0_i8), &
               h_dq, h_lnd, h_lnt, h_lnr, h_lum, h_xa, h_w, h_j
            flush(fm_tap_unit)
         end if
!$OMP END CRITICAL(fm_phase_tap_lock)
      end subroutine fm_phase_tap_relax_sub

      subroutine fm_phase_tap_relax_sub_current(s, substage)
         type (star_info), pointer :: s
         character(len=*), intent(in) :: substage
         character(len=32) :: kind
         if (fm_tap_inited .and. .not. fm_tap_enabled) return
         if (fm_tap_relax_depth > 0) then
            kind = fm_tap_relax_stack(fm_tap_relax_depth)
         else
            kind = 'internal'
         end if
         call fm_phase_tap_relax_sub(s, trim(kind), substage)
      end subroutine fm_phase_tap_relax_sub_current

      subroutine fm_phase_tap_remesh_enter(s)
         type (star_info), pointer :: s
         integer :: nz, sp
         integer(i8) :: h_dq, h_lnd, h_lnt, h_lnr, h_lum, h_v, h_u
         integer(i8) :: h_xa, h_w, h_j
         if (fm_tap_inited .and. .not. fm_tap_enabled) return
!$OMP CRITICAL(fm_phase_tap_lock)
         if (fm_tap_should_emit('remesh', s% model_number)) then
            nz = s% nz
            sp = s% species
            h_dq = fm_tap_hash_real_ptr(.true., s% dq, nz)
            h_lnd = fm_tap_hash_xh_col(s, .true., s% i_lnd, s% lnd, .true., nz)
            h_lnt = fm_tap_hash_xh_col(s, .true., s% i_lnT, s% lnT, .true., nz)
            h_lnr = fm_tap_hash_xh_col(s, .true., s% i_lnR, s% lnR, .true., nz)
            h_lum = fm_tap_hash_xh_col(s, .true., s% i_lum, s% L, .true., nz)
            h_v = fm_tap_hash_xh_col(s, s% v_flag, s% i_v, s% v, .true., nz)
            h_u = fm_tap_hash_xh_col(s, s% u_flag, s% i_u, s% u, .true., nz)
            h_xa = fm_tap_hash_xa(s, nz, sp)
            h_w = fm_tap_hash_real_ptr(s% rotation_flag, s% omega, nz)
            h_j = fm_tap_hash_real_ptr(s% rotation_flag, s% j_rot, nz)
            fm_tap_seq = fm_tap_seq + 1_i8
            write(fm_tap_unit, &
               '(A,1X,I0,1X,I0,1X,I0,1X,I0,1X,I0,16(1X,Z16.16))') &
               'REMESH_ENTER', s% id, fm_tap_seq, s% model_number, nz, &
               s% mesh_call_number, transfer(s% dt, 0_i8), &
               transfer(s% mstar, 0_i8), transfer(s% xmstar, 0_i8), &
               transfer(s% M_center, 0_i8), transfer(s% R_center, 0_i8), &
               transfer(s% L_center, 0_i8), &
               h_dq, h_lnd, h_lnt, h_lnr, h_lum, h_v, h_u, h_xa, h_w, h_j
            call fm_tap_emit_zones('REMESH_ZONE', 'REMESH_ENTER', s)
            flush(fm_tap_unit)
         end if
!$OMP END CRITICAL(fm_phase_tap_lock)
      end subroutine fm_phase_tap_remesh_enter

      subroutine fm_phase_tap_remesh_plan( &
            s, nz_old, nz_new, xq_old, dq_new, xq_new, comes_from, &
            cell_type, which_gval)
         type (star_info), pointer :: s
         integer, intent(in) :: nz_old, nz_new
         real(dp), intent(in) :: xq_old(:), dq_new(:), xq_new(:)
         integer, intent(in) :: comes_from(:), cell_type(:), which_gval(:)
         integer :: k, n_unchanged, n_split, n_merged, n_revised
         integer(i8) :: h_xqo, h_dqn, h_xqn, h_cf, h_ct, h_wg
         if (fm_tap_inited .and. .not. fm_tap_enabled) return
!$OMP CRITICAL(fm_phase_tap_lock)
         if (fm_tap_should_emit('remesh', s% model_number)) then
            n_unchanged = 0
            n_split = 0
            n_merged = 0
            n_revised = 0
            do k = 1, nz_new
               if (cell_type(k) == unchanged_type) then
                  n_unchanged = n_unchanged + 1
               else if (cell_type(k) == split_type) then
                  n_split = n_split + 1
               else if (cell_type(k) == merged_type) then
                  n_merged = n_merged + 1
               else if (cell_type(k) == revised_type) then
                  n_revised = n_revised + 1
               end if
            end do
            h_xqo = fm_tap_hash_real_arr(xq_old, nz_old)
            h_dqn = fm_tap_hash_real_arr(dq_new, nz_new)
            h_xqn = fm_tap_hash_real_arr(xq_new, nz_new)
            h_cf = fm_tap_hash_int_arr(comes_from, nz_new)
            h_ct = fm_tap_hash_int_arr(cell_type, nz_new)
            h_wg = fm_tap_hash_int_arr(which_gval, nz_new)
            fm_tap_seq = fm_tap_seq + 1_i8
            write(fm_tap_unit, &
               '(A,1X,I0,1X,I0,1X,I0,1X,I0,1X,I0,' // &
               '1X,I0,4(1X,I0),6(1X,Z16.16))') &
               'REMESH_PLAN', s% id, fm_tap_seq, s% model_number, &
               nz_old, nz_new, s% mesh_call_number, &
               n_unchanged, n_split, n_merged, n_revised, &
               h_xqo, h_dqn, h_xqn, h_cf, h_ct, h_wg
            flush(fm_tap_unit)
         end if
!$OMP END CRITICAL(fm_phase_tap_lock)
      end subroutine fm_phase_tap_remesh_plan

      subroutine fm_phase_tap_remesh_sub( &
            substage, s, energy_new, has_energy, include_comp)
         character(len=*), intent(in) :: substage
         type (star_info), pointer :: s
         real(dp), intent(in) :: energy_new(:)
         logical, intent(in) :: has_energy, include_comp
         integer :: nz, sp
         logical :: has_lnt, has_vel
         integer(i8) :: h_dq, h_lnd, h_lnt, h_lnr, h_lum, h_v, h_u
         integer(i8) :: h_e, h_xa, h_w, h_j, h_vc, h_dmix
         if (fm_tap_inited .and. .not. fm_tap_enabled) return
!$OMP CRITICAL(fm_phase_tap_lock)
         if (fm_tap_should_emit('remesh', s% model_number)) then
            nz = s% nz
            sp = s% species
            has_lnt = (trim(substage) == 'post_lnt')
            has_vel = (trim(substage) /= 'post_lnr_lnd')
            h_dq = fm_tap_hash_real_ptr(.true., s% dq, nz)
            h_lnd = fm_tap_hash_xh_col(s, .true., s% i_lnd, s% lnd, .false., nz)
            h_lnt = fm_tap_hash_xh_col( &
               s, has_lnt, s% i_lnT, s% lnT, .false., nz)
            h_lnr = fm_tap_hash_xh_col(s, .true., s% i_lnR, s% lnR, .false., nz)
            h_lum = fm_tap_hash_xh_col(s, .true., s% i_lum, s% L, .false., nz)
            h_v = fm_tap_hash_xh_col( &
               s, has_vel .and. s% v_flag, s% i_v, s% v, .false., nz)
            h_u = fm_tap_hash_xh_col( &
               s, has_vel .and. s% u_flag, s% i_u, s% u, .false., nz)
            if (has_energy) then
               h_e = fm_tap_hash_real_arr(energy_new, nz)
            else
               h_e = 0_i8
            end if
            if (include_comp) then
               h_xa = fm_tap_hash_xa(s, nz, sp)
               h_w = fm_tap_hash_real_ptr(s% rotation_flag, s% omega, nz)
               h_j = fm_tap_hash_real_ptr(s% rotation_flag, s% j_rot, nz)
               h_vc = fm_tap_hash_real_ptr(.true., s% mlt_vc, nz)
               h_dmix = fm_tap_hash_real_ptr(.true., s% D_mix, nz)
            else
               h_xa = 0_i8
               h_w = 0_i8
               h_j = 0_i8
               h_vc = 0_i8
               h_dmix = 0_i8
            end if
            fm_tap_seq = fm_tap_seq + 1_i8
            write(fm_tap_unit, &
               '(A,1X,I0,1X,I0,1X,I0,1X,A,1X,I0,1X,I0,15(1X,Z16.16))') &
               'REMESH_SUB', s% id, fm_tap_seq, s% model_number, substage, &
               nz, s% mesh_call_number, &
               transfer(s% mesh_adjust_IE_conservation, 0_i8), &
               transfer(s% mesh_adjust_KE_conservation, 0_i8), &
               h_dq, h_lnd, h_lnt, h_lnr, h_lum, h_v, h_u, &
               h_e, h_xa, h_w, h_j, h_vc, h_dmix
            flush(fm_tap_unit)
         end if
!$OMP END CRITICAL(fm_phase_tap_lock)
      end subroutine fm_phase_tap_remesh_sub

      subroutine fm_phase_tap_remesh_exit(s)
         type (star_info), pointer :: s
         integer :: nz, sp
         integer(i8) :: h_dq, h_lnd, h_lnt, h_lnr, h_lum, h_v, h_u
         integer(i8) :: h_xa, h_w, h_j, h_dw, h_vc, h_dmix
         if (fm_tap_inited .and. .not. fm_tap_enabled) return
!$OMP CRITICAL(fm_phase_tap_lock)
         if (fm_tap_should_emit('remesh', s% model_number)) then
            nz = s% nz
            sp = s% species
            h_dq = fm_tap_hash_real_ptr(.true., s% dq, nz)
            h_lnd = fm_tap_hash_xh_col(s, .true., s% i_lnd, s% lnd, .false., nz)
            h_lnt = fm_tap_hash_xh_col(s, .true., s% i_lnT, s% lnT, .false., nz)
            h_lnr = fm_tap_hash_xh_col(s, .true., s% i_lnR, s% lnR, .false., nz)
            h_lum = fm_tap_hash_xh_col(s, .true., s% i_lum, s% L, .false., nz)
            h_v = fm_tap_hash_xh_col(s, s% v_flag, s% i_v, s% v, .false., nz)
            h_u = fm_tap_hash_xh_col(s, s% u_flag, s% i_u, s% u, .false., nz)
            h_xa = fm_tap_hash_xa(s, nz, sp)
            h_w = fm_tap_hash_real_ptr(s% rotation_flag, s% omega, nz)
            h_j = fm_tap_hash_real_ptr(s% rotation_flag, s% j_rot, nz)
            h_dw = fm_tap_hash_real_ptr( &
               s% rotation_flag .and. s% D_omega_flag, s% D_omega, nz)
            h_vc = fm_tap_hash_real_ptr(.true., s% mlt_vc, nz)
            h_dmix = fm_tap_hash_real_ptr(.true., s% D_mix, nz)
            fm_tap_seq = fm_tap_seq + 1_i8
            write(fm_tap_unit, &
               '(A,1X,I0,1X,I0,1X,I0,1X,I0,1X,I0,15(1X,Z16.16))') &
               'REMESH_EXIT', s% id, fm_tap_seq, s% model_number, nz, &
               s% mesh_call_number, &
               transfer(s% mesh_adjust_IE_conservation, 0_i8), &
               transfer(s% mesh_adjust_KE_conservation, 0_i8), &
               h_dq, h_lnd, h_lnt, h_lnr, h_lum, h_v, h_u, &
               h_xa, h_w, h_j, h_dw, h_vc, h_dmix
            call fm_tap_emit_zones('REMESH_ZONE', 'REMESH_EXIT', s)
            flush(fm_tap_unit)
         end if
!$OMP END CRITICAL(fm_phase_tap_lock)
      end subroutine fm_phase_tap_remesh_exit

      subroutine fm_phase_tap_amr_enter(s, tau_center, old_j)
         type (star_info), pointer :: s
         real(dp), intent(in) :: tau_center, old_j
         integer :: nz, sp
         integer(i8) :: h_dq, h_dm, h_r, h_lnd, h_lnt, h_lnr, h_lum
         integer(i8) :: h_v, h_u, h_e, h_xa, h_w, h_j
         if (fm_tap_inited .and. .not. fm_tap_enabled) return
!$OMP CRITICAL(fm_phase_tap_lock)
         if (fm_tap_should_emit('amr', s% model_number)) then
            nz = s% nz
            sp = s% species
            h_dq = fm_tap_hash_real_ptr(.true., s% dq, nz)
            h_dm = fm_tap_hash_real_ptr(.true., s% dm, nz)
            h_r = fm_tap_hash_real_ptr(.true., s% r, nz)
            h_lnd = fm_tap_hash_xh_col(s, .true., s% i_lnd, s% lnd, .true., nz)
            h_lnt = fm_tap_hash_xh_col(s, .true., s% i_lnT, s% lnT, .true., nz)
            h_lnr = fm_tap_hash_xh_col(s, .true., s% i_lnR, s% lnR, .true., nz)
            h_lum = fm_tap_hash_xh_col(s, .true., s% i_lum, s% L, .true., nz)
            h_v = fm_tap_hash_xh_col(s, s% v_flag, s% i_v, s% v, .true., nz)
            h_u = fm_tap_hash_xh_col(s, s% u_flag, s% i_u, s% u, .true., nz)
            h_e = fm_tap_hash_real_ptr(.true., s% energy, nz)
            h_xa = fm_tap_hash_xa(s, nz, sp)
            h_w = fm_tap_hash_real_ptr(s% rotation_flag, s% omega, nz)
            h_j = fm_tap_hash_real_ptr(s% rotation_flag, s% j_rot, nz)
            fm_tap_seq = fm_tap_seq + 1_i8
            write(fm_tap_unit, &
               '(A,1X,I0,1X,I0,1X,I0,1X,I0,1X,I0,15(1X,Z16.16))') &
               'AMR_ENTER', s% id, fm_tap_seq, s% model_number, nz, &
               s% mesh_call_number, transfer(tau_center, 0_i8), &
               transfer(old_j, 0_i8), &
               h_dq, h_dm, h_r, h_lnd, h_lnt, h_lnr, h_lum, &
               h_v, h_u, h_e, h_xa, h_w, h_j
            call fm_tap_emit_zones('AMR_ZONE', 'AMR_ENTER', s)
            flush(fm_tap_unit)
         end if
!$OMP END CRITICAL(fm_phase_tap_lock)
      end subroutine fm_phase_tap_amr_enter

      subroutine fm_phase_tap_amr_split(s, mode, iter, i_split, nz_before)
         type (star_info), pointer :: s
         character(len=*), intent(in) :: mode
         integer, intent(in) :: iter, i_split, nz_before
         integer :: nz, sp, i, ip
         real(dp) :: lnd_i, lnd_p, lnt_i, lnt_p, lnr_i, lnr_p
         real(dp) :: lum_i, lum_p, xa_i, xa_p
         integer(i8) :: h_dm, h_r, h_lnd, h_lnt, h_lnr, h_lum, h_e, h_xa, h_j
         if (fm_tap_inited .and. .not. fm_tap_enabled) return
!$OMP CRITICAL(fm_phase_tap_lock)
         if (fm_tap_should_emit('amr', s% model_number)) then
            nz = s% nz
            sp = s% species
            i = max(1, min(i_split, nz))
            ip = min(i + 1, nz)
            lnd_i = fm_tap_val_xh(s, .true., s% i_lnd, s% lnd, i)
            lnd_p = fm_tap_val_xh(s, .true., s% i_lnd, s% lnd, ip)
            lnt_i = fm_tap_val_xh(s, .true., s% i_lnT, s% lnT, i)
            lnt_p = fm_tap_val_xh(s, .true., s% i_lnT, s% lnT, ip)
            lnr_i = fm_tap_val_xh(s, .true., s% i_lnR, s% lnR, i)
            lnr_p = fm_tap_val_xh(s, .true., s% i_lnR, s% lnR, ip)
            lum_i = fm_tap_val_xh(s, .true., s% i_lum, s% L, i)
            lum_p = fm_tap_val_xh(s, .true., s% i_lum, s% L, ip)
            xa_i = 0d0
            xa_p = 0d0
            if (sp > 0 .and. associated(s% xa)) then
               xa_i = s% xa(1, i)
               xa_p = s% xa(1, ip)
            end if
            h_dm = fm_tap_hash_real_ptr(.true., s% dm, nz)
            h_r = fm_tap_hash_real_ptr(.true., s% r, nz)
            h_lnd = fm_tap_hash_xh_col(s, .true., s% i_lnd, s% lnd, .true., nz)
            h_lnt = fm_tap_hash_xh_col(s, .true., s% i_lnT, s% lnT, .true., nz)
            h_lnr = fm_tap_hash_xh_col(s, .true., s% i_lnR, s% lnR, .true., nz)
            h_lum = fm_tap_hash_xh_col(s, .true., s% i_lum, s% L, .true., nz)
            h_e = fm_tap_hash_real_ptr(.true., s% energy, nz)
            h_xa = fm_tap_hash_xa(s, nz, sp)
            h_j = fm_tap_hash_real_ptr(s% rotation_flag, s% j_rot, nz)
            fm_tap_seq = fm_tap_seq + 1_i8
            write(fm_tap_unit, &
               '(A,1X,I0,1X,I0,1X,I0,1X,A,4(1X,I0),25(1X,Z16.16))') &
               'AMR_SPLIT', s% id, fm_tap_seq, s% model_number, mode, &
               iter, i_split, nz_before, nz, &
               transfer(s% dm(i), 0_i8), transfer(s% dm(ip), 0_i8), &
               transfer(s% r(i), 0_i8), transfer(s% r(ip), 0_i8), &
               transfer(lnd_i, 0_i8), transfer(lnd_p, 0_i8), &
               transfer(lnt_i, 0_i8), transfer(lnt_p, 0_i8), &
               transfer(lnr_i, 0_i8), transfer(lnr_p, 0_i8), &
               transfer(lum_i, 0_i8), transfer(lum_p, 0_i8), &
               transfer(s% energy(i), 0_i8), transfer(s% energy(ip), 0_i8), &
               transfer(xa_i, 0_i8), transfer(xa_p, 0_i8), &
               h_dm, h_r, h_lnd, h_lnt, h_lnr, h_lum, h_e, h_xa, h_j
            flush(fm_tap_unit)
         end if
!$OMP END CRITICAL(fm_phase_tap_lock)
      end subroutine fm_phase_tap_amr_split

      subroutine fm_phase_tap_amr_merge(s, mode, iter, i_merge, nz_before)
         type (star_info), pointer :: s
         character(len=*), intent(in) :: mode
         integer, intent(in) :: iter, i_merge, nz_before
         integer :: nz, sp, i
         real(dp) :: lnd_i, lnt_i, lnr_i, lum_i, xa_i
         integer(i8) :: h_dm, h_r, h_lnd, h_lnt, h_lnr, h_lum, h_e, h_xa, h_j
         if (fm_tap_inited .and. .not. fm_tap_enabled) return
!$OMP CRITICAL(fm_phase_tap_lock)
         if (fm_tap_should_emit('amr', s% model_number)) then
            nz = s% nz
            sp = s% species
            i = max(1, min(i_merge, nz))
            lnd_i = fm_tap_val_xh(s, .true., s% i_lnd, s% lnd, i)
            lnt_i = fm_tap_val_xh(s, .true., s% i_lnT, s% lnT, i)
            lnr_i = fm_tap_val_xh(s, .true., s% i_lnR, s% lnR, i)
            lum_i = fm_tap_val_xh(s, .true., s% i_lum, s% L, i)
            xa_i = 0d0
            if (sp > 0 .and. associated(s% xa)) xa_i = s% xa(1, i)
            h_dm = fm_tap_hash_real_ptr(.true., s% dm, nz)
            h_r = fm_tap_hash_real_ptr(.true., s% r, nz)
            h_lnd = fm_tap_hash_xh_col(s, .true., s% i_lnd, s% lnd, .true., nz)
            h_lnt = fm_tap_hash_xh_col(s, .true., s% i_lnT, s% lnT, .true., nz)
            h_lnr = fm_tap_hash_xh_col(s, .true., s% i_lnR, s% lnR, .true., nz)
            h_lum = fm_tap_hash_xh_col(s, .true., s% i_lum, s% L, .true., nz)
            h_e = fm_tap_hash_real_ptr(.true., s% energy, nz)
            h_xa = fm_tap_hash_xa(s, nz, sp)
            h_j = fm_tap_hash_real_ptr(s% rotation_flag, s% j_rot, nz)
            fm_tap_seq = fm_tap_seq + 1_i8
            write(fm_tap_unit, &
               '(A,1X,I0,1X,I0,1X,I0,1X,A,4(1X,I0),17(1X,Z16.16))') &
               'AMR_MERGE', s% id, fm_tap_seq, s% model_number, mode, &
               iter, i_merge, nz_before, nz, &
               transfer(s% dm(i), 0_i8), transfer(s% r(i), 0_i8), &
               transfer(lnd_i, 0_i8), transfer(lnt_i, 0_i8), &
               transfer(lnr_i, 0_i8), transfer(lum_i, 0_i8), &
               transfer(s% energy(i), 0_i8), transfer(xa_i, 0_i8), &
               h_dm, h_r, h_lnd, h_lnt, h_lnr, h_lum, h_e, h_xa, h_j
            flush(fm_tap_unit)
         end if
!$OMP END CRITICAL(fm_phase_tap_lock)
      end subroutine fm_phase_tap_amr_merge

      subroutine fm_phase_tap_amr_stash_counts(nz_old, num_split, num_merge)
         integer, intent(in) :: nz_old, num_split, num_merge
         fm_tap_amr_nz_old = nz_old
         fm_tap_amr_num_split = num_split
         fm_tap_amr_num_merge = num_merge
      end subroutine fm_phase_tap_amr_stash_counts

      subroutine fm_phase_tap_amr_exit(s, old_j, new_j)
         type (star_info), pointer :: s
         real(dp), intent(in) :: old_j, new_j
         integer :: nz, sp
         integer(i8) :: h_dq, h_dm, h_r, h_lnd, h_lnt, h_lnr, h_lum
         integer(i8) :: h_v, h_u, h_e, h_xa, h_w, h_j
         if (fm_tap_inited .and. .not. fm_tap_enabled) return
!$OMP CRITICAL(fm_phase_tap_lock)
         if (fm_tap_should_emit('amr', s% model_number)) then
            nz = s% nz
            sp = s% species
            h_dq = fm_tap_hash_real_ptr(.true., s% dq, nz)
            h_dm = fm_tap_hash_real_ptr(.true., s% dm, nz)
            h_r = fm_tap_hash_real_ptr(.true., s% r, nz)
            h_lnd = fm_tap_hash_xh_col(s, .true., s% i_lnd, s% lnd, .true., nz)
            h_lnt = fm_tap_hash_xh_col(s, .true., s% i_lnT, s% lnT, .true., nz)
            h_lnr = fm_tap_hash_xh_col(s, .true., s% i_lnR, s% lnR, .true., nz)
            h_lum = fm_tap_hash_xh_col(s, .true., s% i_lum, s% L, .true., nz)
            h_v = fm_tap_hash_xh_col(s, s% v_flag, s% i_v, s% v, .true., nz)
            h_u = fm_tap_hash_xh_col(s, s% u_flag, s% i_u, s% u, .true., nz)
            h_e = fm_tap_hash_real_ptr(.true., s% energy, nz)
            h_xa = fm_tap_hash_xa(s, nz, sp)
            h_w = fm_tap_hash_real_ptr(s% rotation_flag, s% omega, nz)
            h_j = fm_tap_hash_real_ptr(s% rotation_flag, s% j_rot, nz)
            fm_tap_seq = fm_tap_seq + 1_i8
            write(fm_tap_unit, &
               '(A,1X,I0,1X,I0,1X,I0,5(1X,I0),15(1X,Z16.16))') &
               'AMR_EXIT', s% id, fm_tap_seq, s% model_number, &
               fm_tap_amr_nz_old, nz, fm_tap_amr_num_split, &
               fm_tap_amr_num_merge, s% mesh_call_number, &
               transfer(old_j, 0_i8), transfer(new_j, 0_i8), &
               h_dq, h_dm, h_r, h_lnd, h_lnt, h_lnr, h_lum, &
               h_v, h_u, h_e, h_xa, h_w, h_j
            call fm_tap_emit_zones('AMR_ZONE', 'AMR_EXIT', s)
            flush(fm_tap_unit)
         end if
!$OMP END CRITICAL(fm_phase_tap_lock)
      end subroutine fm_phase_tap_amr_exit

      end module star_utils"""

FileEdits = tuple[tuple[str, str], ...]

STAR_UTILS_EDITS: FileEdits = (
    ("      public :: set_zero_alpha_rti", STAR_UTILS_PUBLIC),
    (
        "      logical, parameter :: mdb = .false.\n\n      contains",
        STAR_UTILS_STATE_AND_SUBS,
    ),
    ("      end module star_utils", STAR_UTILS_PROCS),
)

RUN_STAR_SUPPORT_EDITS: FileEdits = (
    (
        "      use other_extras\n\n      implicit none",
        "      use other_extras\n"
        "      use star_utils, only: fm_phase_tap_begin_run  "
        "! FLEXMESA_PHASE_TAP\n\n"
        "      implicit none",
    ),
    (
        "         restart_filename = 'restart_photo'\n"
        "         call start_run1_star( &",
        "         restart_filename = 'restart_photo'\n"
        "         call fm_phase_tap_begin_run()\n"
        "         call start_run1_star( &",
    ),
)

ADJUST_MESH_EDITS: FileEdits = (
    (
        "         s% mesh_call_number = s% mesh_call_number + 1",
        "         s% mesh_call_number = s% mesh_call_number + 1\n"
        "         call fm_phase_tap_remesh_enter(s)  ! FLEXMESA_PHASE_TAP",
    ),
    (
        "         call set_xqs(nz, xq_new, s% dq, ierr)\n"
        "         if (ierr /= 0) then\n"
        "            if (dbg) write(*,*) 'set_qs ierr in adjust mesh'\n"
        "            s% result_reason = adjust_mesh_failed\n"
        "            s% termination_code = t_adjust_mesh_failed\n"
        "            remesh = terminate\n"
        "            call dealloc\n"
        "            return\n"
        "         end if",
        "         call set_xqs(nz, xq_new, s% dq, ierr)\n"
        "         if (ierr /= 0) then\n"
        "            if (dbg) write(*,*) 'set_qs ierr in adjust mesh'\n"
        "            s% result_reason = adjust_mesh_failed\n"
        "            s% termination_code = t_adjust_mesh_failed\n"
        "            remesh = terminate\n"
        "            call dealloc\n"
        "            return\n"
        "         end if\n"
        "         call fm_phase_tap_remesh_plan( &\n"
        "            s, nz_old, nz, xq_old, s% dq, xq_new, &\n"
        "            comes_from, cell_type, which_gval)",
    ),
    (
        "         call dealloc\n\n"
        "         if (dbg_remesh .or. dbg) write(*,*) 'finished adjust mesh'",
        "         call dealloc\n"
        "         call fm_phase_tap_remesh_exit(s)\n\n"
        "         if (dbg_remesh .or. dbg) write(*,*) 'finished adjust mesh'",
    ),
)

MESH_ADJUST_EDITS: FileEdits = (
    (
        "      use star_utils, only: get_r_from_xh, store_r_in_xh, "
        "store_rho_in_xh, &\n"
        "         get_lnT_from_xh, store_lnT_in_xh, store_lnd_in_xh",
        "      use star_utils, only: get_r_from_xh, store_r_in_xh, "
        "store_rho_in_xh, &\n"
        "         get_lnT_from_xh, store_lnT_in_xh, store_lnd_in_xh\n"
        "      use star_utils, only: fm_phase_tap_remesh_sub  "
        "! FLEXMESA_PHASE_TAP",
    ),
    (
        "            tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7, ierr)\n"
        "         if (failed('do_lnR_and_lnd')) return",
        "            tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7, ierr)\n"
        "         if (failed('do_lnR_and_lnd')) return\n"
        "         call fm_phase_tap_remesh_sub( &\n"
        "            'post_lnr_lnd', s, energy_new, .false., .false.)",
    ),
    (
        "         if (s% RSP2_flag) then  ! calculate new etrb to "
        "conserve turbulent energy",
        "         call fm_phase_tap_remesh_sub( &\n"
        "            'post_vel', s, energy_new, .false., .false.)\n\n"
        "         if (s% RSP2_flag) then  ! calculate new etrb to "
        "conserve turbulent energy",
    ),
    (
        "         ! needed because do1_lnT evaluates PE\n"
        "         call set_m_grav_and_grav(s)",
        "         ! needed because do1_lnT evaluates PE\n"
        "         call set_m_grav_and_grav(s)\n"
        "         call fm_phase_tap_remesh_sub( &\n"
        "            'post_comp_rot', s, energy_new, .false., .true.)",
    ),
    (
        "         s% mesh_adjust_IE_conservation = err",
        "         s% mesh_adjust_IE_conservation = err\n"
        "         call fm_phase_tap_remesh_sub( &\n"
        "            'post_lnt', s, energy_new, .true., .true.)",
    ),
)

SPLIT_MERGE_EDITS: FileEdits = (
    (
        "         use star_utils, only: total_angular_momentum, set_dm_bar\n\n"
        "         type (star_info), pointer :: s\n"
        "         real(dp) :: old_J, new_J\n"
        "         integer :: ierr",
        "         use star_utils, only: total_angular_momentum, set_dm_bar\n"
        "         use star_utils, only: fm_phase_tap_amr_enter, &\n"
        "            fm_phase_tap_amr_exit  ! FLEXMESA_PHASE_TAP\n\n"
        "         type (star_info), pointer :: s\n"
        "         real(dp) :: old_J, new_J\n"
        "         real(dp) :: tap_tau_c, tap_old_j, tap_new_j\n"
        "         integer :: ierr\n"
        "         integer :: tap_k",
    ),
    (
        "         if (s% rotation_flag) old_J = total_angular_momentum(s)",
        "         if (s% rotation_flag) old_J = total_angular_momentum(s)\n"
        "         tap_old_j = 0d0\n"
        "         tap_new_j = 0d0\n"
        "         if (s% rotation_flag) tap_old_j = old_J\n"
        "         if (s% nz >= 3) then\n"
        "            tap_k = s% nz\n"
        "            tap_tau_c = s% tau(tap_k) + "
        "s% dm(tap_k)*s% opacity(tap_k) &\n"
        "               /(pi4*s% rmid(tap_k)*s% rmid(tap_k))\n"
        "            call fm_phase_tap_amr_enter(s, tap_tau_c, tap_old_j)\n"
        "         end if",
    ),
    (
        "         if (s% rotation_flag) then\n"
        "            new_J = total_angular_momentum(s)\n"
        "            if (abs((old_J-new_J)/old_J)>1d-14) then\n"
        '               write(*,*) "Error in angular momentum conservation '
        'from amr split merge"\n'
        "               s% result_reason = adjust_mesh_failed\n"
        "               s% termination_code = t_adjust_mesh_failed\n"
        "               remesh_split_merge = terminate\n"
        "               return\n"
        "            end if\n"
        "         end if",
        "         if (s% rotation_flag) then\n"
        "            new_J = total_angular_momentum(s)\n"
        "            if (abs((old_J-new_J)/old_J)>1d-14) then\n"
        '               write(*,*) "Error in angular momentum conservation '
        'from amr split merge"\n'
        "               s% result_reason = adjust_mesh_failed\n"
        "               s% termination_code = t_adjust_mesh_failed\n"
        "               remesh_split_merge = terminate\n"
        "               return\n"
        "            end if\n"
        "         end if\n"
        "         if (s% rotation_flag) tap_new_j = new_J\n"
        "         call fm_phase_tap_amr_exit(s, tap_old_j, tap_new_j)",
    ),
    (
        "         use star_utils, only: get_r_from_xh\n"
        "         type (star_info), pointer :: s\n"
        "         integer, intent(out) :: ierr",
        "         use star_utils, only: get_r_from_xh\n"
        "         use star_utils, only: fm_phase_tap_amr_split, &\n"
        "            fm_phase_tap_amr_merge, fm_phase_tap_amr_stash_counts\n"
        "         type (star_info), pointer :: s\n"
        "         integer, intent(out) :: ierr\n"
        "         integer :: tap_nz_before",
    ),
    (
        "            call do_merge(s, iTooSmall, species, new_xa, ierr)\n"
        "            if (ierr /= 0) return\n"
        "            num_merge = num_merge + 1\n"
        "            if (s% trace_split_merge_amr) then\n"
        "               call report_energies(s,'after emergency_merge')",
        "            tap_nz_before = s% nz\n"
        "            call do_merge(s, iTooSmall, species, new_xa, ierr)\n"
        "            if (ierr /= 0) return\n"
        "            num_merge = num_merge + 1\n"
        "            call fm_phase_tap_amr_merge( &\n"
        "               s, 'emerg', iter, iTooSmall, tap_nz_before)\n"
        "            if (s% trace_split_merge_amr) then\n"
        "               call report_energies(s,'after emergency_merge')",
    ),
    (
        "            call do_split(s, iTooBig, species, tau_center, "
        "grad_xa, new_xa, ierr)\n"
        "            if (ierr /= 0) return\n"
        "            num_split = num_split + 1\n"
        "            if (s% trace_split_merge_amr) then\n"
        "               call report_energies(s,'after emergency_split')",
        "            tap_nz_before = s% nz\n"
        "            call do_split(s, iTooBig, species, tau_center, "
        "grad_xa, new_xa, ierr)\n"
        "            if (ierr /= 0) return\n"
        "            num_split = num_split + 1\n"
        "            call fm_phase_tap_amr_split( &\n"
        "               s, 'emerg', iter, iTooBig, tap_nz_before)\n"
        "            if (s% trace_split_merge_amr) then\n"
        "               call report_energies(s,'after emergency_split')",
    ),
    (
        "         if (s% model_number == -6918) "
        "call mesa_error(__FILE__,__LINE__,'amr')",
        "         call fm_phase_tap_amr_stash_counts("
        "nz_old, num_split, num_merge)\n"
        "         if (s% model_number == -6918) "
        "call mesa_error(__FILE__,__LINE__,'amr')",
    ),
    (
        "            call do_merge(s, iTooSmall, species, new_xa, ierr)\n"
        "            if (ierr /= 0) return\n"
        "            num_merge = num_merge + 1\n"
        "            if (s% trace_split_merge_amr) then\n"
        "               call report_energies(s,'after merge')",
        "            tap_nz_before = s% nz\n"
        "            call do_merge(s, iTooSmall, species, new_xa, ierr)\n"
        "            if (ierr /= 0) return\n"
        "            num_merge = num_merge + 1\n"
        "            call fm_phase_tap_amr_merge( &\n"
        "               s, 'iter', iter, iTooSmall, tap_nz_before)\n"
        "            if (s% trace_split_merge_amr) then\n"
        "               call report_energies(s,'after merge')",
    ),
    (
        "            call do_split(s, iTooBig, species, tau_center, "
        "grad_xa, new_xa, ierr)\n"
        "            if (ierr /= 0) return\n"
        "            num_split = num_split + 1\n"
        "            if (s% trace_split_merge_amr) then\n"
        "               call report_energies(s,'after split')",
        "            tap_nz_before = s% nz\n"
        "            call do_split(s, iTooBig, species, tau_center, "
        "grad_xa, new_xa, ierr)\n"
        "            if (ierr /= 0) return\n"
        "            num_split = num_split + 1\n"
        "            call fm_phase_tap_amr_split( &\n"
        "               s, 'iter', iter, iTooBig, tap_nz_before)\n"
        "            if (s% trace_split_merge_amr) then\n"
        "               call report_energies(s,'after split')",
    ),
)

RELAX_EDITS: FileEdits = (
    (
        "      module relax\n\n      use star_private_def",
        "      module relax\n\n"
        "      use star_private_def\n"
        "      use star_utils, only: fm_phase_tap_relax_enter, &\n"
        "         fm_phase_tap_relax_exit, fm_phase_tap_relax_pop, &\n"
        "         fm_phase_tap_relax_sub_current  ! FLEXMESA_PHASE_TAP",
    ),
    # do_relax_mass
    (
        "         if (new_mass <= 0) then\n"
        "            ierr = -1\n"
        "            write(*,*) 'invalid new mass'\n"
        "            return\n"
        "         end if",
        "         if (new_mass <= 0) then\n"
        "            ierr = -1\n"
        "            write(*,*) 'invalid new mass'\n"
        "            return\n"
        "         end if\n"
        "         call fm_phase_tap_relax_enter(s, 'mass')",
    ),
    (
        "         call error_check('relax mass',ierr)\n\n"
        "         write(*,2) 's% max_model_number', s% max_model_number",
        "         call error_check('relax mass',ierr)\n"
        "         if (ierr == 0) then\n"
        "            call fm_phase_tap_relax_exit(s, 'mass')\n"
        "         else\n"
        "            call fm_phase_tap_relax_pop()\n"
        "         end if\n\n"
        "         write(*,2) 's% max_model_number', s% max_model_number",
    ),
    # do_relax_composition
    (
        "         call store_rpar(species, num_pts, ierr)\n"
        "         if (ierr /= 0) return\n\n"
        "         max_model_number = s% max_model_number",
        "         call store_rpar(species, num_pts, ierr)\n"
        "         if (ierr /= 0) return\n"
        "         call fm_phase_tap_relax_enter(s, 'comp')\n\n"
        "         max_model_number = s% max_model_number",
    ),
    (
        "         call error_check('relax composition',ierr)\n\n"
        "         deallocate(rpar)",
        "         call error_check('relax composition',ierr)\n"
        "         if (ierr == 0) then\n"
        "            call fm_phase_tap_relax_exit(s, 'comp')\n"
        "         else\n"
        "            call fm_phase_tap_relax_pop()\n"
        "         end if\n\n"
        "         deallocate(rpar)",
    ),
    # do_relax_entropy
    (
        "         call store_rpar(num_pts, ierr)\n"
        "         if (ierr /= 0) return\n\n"
        "         ! need to use global variables, as relax_entropy uses",
        "         call store_rpar(num_pts, ierr)\n"
        "         if (ierr /= 0) return\n"
        "         call fm_phase_tap_relax_enter(s, 'entropy')\n\n"
        "         ! need to use global variables, as relax_entropy uses",
    ),
    (
        "         call error_check('relax entropy',ierr)\n\n"
        "         deallocate(rpar)",
        "         call error_check('relax entropy',ierr)\n"
        "         if (ierr == 0) then\n"
        "            call fm_phase_tap_relax_exit(s, 'entropy')\n"
        "         else\n"
        "            call fm_phase_tap_relax_pop()\n"
        "         end if\n\n"
        "         deallocate(rpar)",
    ),
    # do_relax_angular_momentum
    (
        "         call store_rpar(num_pts, ierr)\n"
        "         if (ierr /= 0) return\n\n"
        "         ! need to use global variables, as "
        "relax_angular_momentum uses",
        "         call store_rpar(num_pts, ierr)\n"
        "         if (ierr /= 0) return\n"
        "         call fm_phase_tap_relax_enter(s, 'jrot')\n\n"
        "         ! need to use global variables, as "
        "relax_angular_momentum uses",
    ),
    (
        "         call error_check('relax angular momentum',ierr)",
        "         call error_check('relax angular momentum',ierr)\n"
        "         if (ierr == 0) then\n"
        "            call fm_phase_tap_relax_exit(s, 'jrot')\n"
        "         else\n"
        "            call fm_phase_tap_relax_pop()\n"
        "         end if",
    ),
    # do_relax_uniform_omega
    (
        "         if (num_steps_to_relax_rotation <= 0) then\n"
        "            ierr = -1\n"
        "            write(*,2) 'invalid num_steps_to_relax_rotation', "
        "num_steps_to_relax_rotation\n"
        "            return\n"
        "         end if",
        "         if (num_steps_to_relax_rotation <= 0) then\n"
        "            ierr = -1\n"
        "            write(*,2) 'invalid num_steps_to_relax_rotation', "
        "num_steps_to_relax_rotation\n"
        "            return\n"
        "         end if\n"
        "         call fm_phase_tap_relax_enter(s, 'uniform_omega')",
    ),
    (
        "         call error_check('relax uniform omega',ierr)\n"
        "         s% D_omega(1:s% nz) = 0\n"
        "         s% am_nu_rot(1:s% nz) = 0",
        "         call error_check('relax uniform omega',ierr)\n"
        "         s% D_omega(1:s% nz) = 0\n"
        "         s% am_nu_rot(1:s% nz) = 0\n"
        "         if (ierr == 0) then\n"
        "            call fm_phase_tap_relax_exit(s, 'uniform_omega')\n"
        "         else\n"
        "            call fm_phase_tap_relax_pop()\n"
        "         end if",
    ),
    # do_relax_tau_factor
    (
        "         tau_factor = s% tau_factor\n"
        "         if (abs(new_tau_factor - tau_factor) <= 1d-6) then\n"
        "            s% tau_factor = new_tau_factor\n"
        "            return\n"
        "         end if",
        "         tau_factor = s% tau_factor\n"
        "         if (abs(new_tau_factor - tau_factor) <= 1d-6) then\n"
        "            s% tau_factor = new_tau_factor\n"
        "            return\n"
        "         end if\n"
        "         call fm_phase_tap_relax_enter(s, 'tau_factor')",
    ),
    (
        "         call error_check('relax tau factor',ierr)",
        "         call error_check('relax tau factor',ierr)\n"
        "         if (ierr == 0) then\n"
        "            call fm_phase_tap_relax_exit(s, 'tau_factor')\n"
        "         else\n"
        "            call fm_phase_tap_relax_pop()\n"
        "         end if",
    ),
    # do_relax_irradiation
    (
        "         if (all_same) return",
        "         if (all_same) return\n"
        "         call fm_phase_tap_relax_enter(s, 'irradiation')",
    ),
    (
        "         call error_check('relax irradiation',ierr)",
        "         call error_check('relax irradiation',ierr)\n"
        "         if (ierr == 0) then\n"
        "            call fm_phase_tap_relax_exit(s, 'irradiation')\n"
        "         else\n"
        "            call fm_phase_tap_relax_pop()\n"
        "         end if",
    ),
    # do_relax_core
    (
        "         current_core_mass = s% M_center/Msun\n"
        "         if (abs(new_core_mass - current_core_mass) "
        "<= 1d-12*new_core_mass) then\n"
        "            call do1_relax_core(s, new_core_mass, "
        "core_avg_rho, core_avg_eps, ierr)\n"
        "            if (ierr /= 0) then\n"
        "               write(*,*) 'failed in do1_relax_core'\n"
        "            end if\n"
        "            return\n"
        "         end if",
        "         current_core_mass = s% M_center/Msun\n"
        "         if (abs(new_core_mass - current_core_mass) "
        "<= 1d-12*new_core_mass) then\n"
        "            call do1_relax_core(s, new_core_mass, "
        "core_avg_rho, core_avg_eps, ierr)\n"
        "            if (ierr /= 0) then\n"
        "               write(*,*) 'failed in do1_relax_core'\n"
        "            end if\n"
        "            return\n"
        "         end if\n"
        "         call fm_phase_tap_relax_enter(s, 'core')",
    ),
    (
        "         call error_check('relax core',ierr)",
        "         call error_check('relax core',ierr)\n"
        "         if (ierr == 0) then\n"
        "            call fm_phase_tap_relax_exit(s, 'core')\n"
        "         else\n"
        "            call fm_phase_tap_relax_pop()\n"
        "         end if",
    ),
    # do_relax_mass_scale
    (
        "         if (abs(new_mass - s% star_mass) <= 1d-12*new_mass) then\n"
        "            s% star_mass = new_mass\n"
        "            s% mstar = new_mass*Msun\n"
        "            s% xmstar = s% mstar - s% M_center\n"
        "            return\n"
        "         end if\n"
        "         write(*,'(A)')\n"
        "         write(*,1) 'relax_mass_scale'",
        "         if (abs(new_mass - s% star_mass) <= 1d-12*new_mass) then\n"
        "            s% star_mass = new_mass\n"
        "            s% mstar = new_mass*Msun\n"
        "            s% xmstar = s% mstar - s% M_center\n"
        "            return\n"
        "         end if\n"
        "         call fm_phase_tap_relax_enter(s, 'mass_scale')\n"
        "         write(*,'(A)')\n"
        "         write(*,1) 'relax_mass_scale'",
    ),
    (
        "         call error_check('relax mass scale',ierr)",
        "         call error_check('relax mass scale',ierr)\n"
        "         if (ierr == 0) then\n"
        "            call fm_phase_tap_relax_exit(s, 'mass_scale')\n"
        "         else\n"
        "            call fm_phase_tap_relax_pop()\n"
        "         end if",
    ),
    # do_relax_M_center
    (
        "         if (abs(new_mass - s% star_mass) <= 1d-6) then\n"
        "            s% star_mass = new_mass\n"
        "            s% mstar = new_mass*Msun\n"
        "            s% xmstar = s% mstar - s% M_center\n"
        "            return\n"
        "         end if\n"
        "         write(*,'(A)')\n"
        "         write(*,1) 'current star_mass', s% star_mass",
        "         if (abs(new_mass - s% star_mass) <= 1d-6) then\n"
        "            s% star_mass = new_mass\n"
        "            s% mstar = new_mass*Msun\n"
        "            s% xmstar = s% mstar - s% M_center\n"
        "            return\n"
        "         end if\n"
        "         call fm_phase_tap_relax_enter(s, 'm_center')\n"
        "         write(*,'(A)')\n"
        "         write(*,1) 'current star_mass', s% star_mass",
    ),
    (
        "         call error_check('relax M center',ierr)",
        "         call error_check('relax M center',ierr)\n"
        "         if (ierr == 0) then\n"
        "            call fm_phase_tap_relax_exit(s, 'm_center')\n"
        "         else\n"
        "            call fm_phase_tap_relax_pop()\n"
        "         end if",
    ),
    # do_relax_num_steps
    (
        "         call get_star_ptr(id, s, ierr)\n"
        "         if (ierr /= 0) return\n\n"
        "         write(*,'(A)')\n"
        "         write(*,2) 'relax_num_steps', num_steps",
        "         call get_star_ptr(id, s, ierr)\n"
        "         if (ierr /= 0) return\n"
        "         call fm_phase_tap_relax_enter(s, 'num_steps')\n\n"
        "         write(*,'(A)')\n"
        "         write(*,2) 'relax_num_steps', num_steps",
    ),
    (
        "         call error_check('relax num steps',ierr)",
        "         call error_check('relax num steps',ierr)\n"
        "         if (ierr == 0) then\n"
        "            call fm_phase_tap_relax_exit(s, 'num_steps')\n"
        "         else\n"
        "            call fm_phase_tap_relax_pop()\n"
        "         end if",
    ),
    # do_relax_to_radiative_core
    (
        "         call get_star_ptr(id, s, ierr)\n"
        "         if (ierr /= 0) return\n\n"
        "         if (s% star_mass < "
        "s% job% pre_ms_check_radiative_core_min_mass) then\n"
        "            write(*,*) 'stop relax to begin radiative core "
        "because star_mass < pre_ms_check_radiative_core_min_mass'\n"
        "            return\n"
        "         end if",
        "         call get_star_ptr(id, s, ierr)\n"
        "         if (ierr /= 0) return\n"
        "         call fm_phase_tap_relax_enter(s, 'rad_core')\n\n"
        "         if (s% star_mass < "
        "s% job% pre_ms_check_radiative_core_min_mass) then\n"
        "            write(*,*) 'stop relax to begin radiative core "
        "because star_mass < pre_ms_check_radiative_core_min_mass'\n"
        "            call fm_phase_tap_relax_exit(s, 'rad_core')\n"
        "            return\n"
        "         end if",
    ),
    (
        "         call error_check('relax_to_radiative_core',ierr)",
        "         call error_check('relax_to_radiative_core',ierr)\n"
        "         if (ierr == 0) then\n"
        "            call fm_phase_tap_relax_exit(s, 'rad_core')\n"
        "         else\n"
        "            call fm_phase_tap_relax_pop()\n"
        "         end if",
    ),
    # do_relax_Z
    (
        "         if (abs(new_z - z) <= 1d-6*z) return\n"
        "         if (max(new_z, z) > 1d-6) then\n"
        "            if (abs(new_z - z) <= 1d-3*new_z) then\n"
        "               call set_z(s, new_z, 1, s% nz, ierr)\n"
        "               return\n"
        "            end if\n"
        "         end if",
        "         if (abs(new_z - z) <= 1d-6*z) return\n"
        "         call fm_phase_tap_relax_enter(s, 'z')\n"
        "         if (max(new_z, z) > 1d-6) then\n"
        "            if (abs(new_z - z) <= 1d-3*new_z) then\n"
        "               call set_z(s, new_z, 1, s% nz, ierr)\n"
        "               if (ierr == 0) then\n"
        "                  call fm_phase_tap_relax_exit(s, 'z')\n"
        "               else\n"
        "                  call fm_phase_tap_relax_pop()\n"
        "               end if\n"
        "               return\n"
        "            end if\n"
        "         end if",
    ),
    (
        "         call error_check('relax Z',ierr)",
        "         call error_check('relax Z',ierr)\n"
        "         if (ierr == 0) then\n"
        "            call fm_phase_tap_relax_exit(s, 'z')\n"
        "         else\n"
        "            call fm_phase_tap_relax_pop()\n"
        "         end if",
    ),
    # do_relax_Y
    (
        "         if (new_Y < 0 .or. new_Y > 1) then\n"
        "            ierr = -1\n"
        "            write(*,*) 'invalid new_Y', new_Y\n"
        "            return\n"
        "         end if",
        "         if (new_Y < 0 .or. new_Y > 1) then\n"
        "            ierr = -1\n"
        "            write(*,*) 'invalid new_Y', new_Y\n"
        "            return\n"
        "         end if\n"
        "         call fm_phase_tap_relax_enter(s, 'y')",
    ),
    (
        "         call error_check('relax Y',ierr)",
        "         call error_check('relax Y',ierr)\n"
        "         if (ierr == 0) then\n"
        "            call fm_phase_tap_relax_exit(s, 'y')\n"
        "         else\n"
        "            call fm_phase_tap_relax_pop()\n"
        "         end if",
    ),
    # do_internal_evolve
    (
        "         s% termination_code = -1\n         s% doing_relax = .true.",
        "         call fm_phase_tap_relax_sub_current(s, 'before_evolve')\n"
        "         s% termination_code = -1\n"
        "         s% doing_relax = .true.",
    ),
    (
        "            result = finish_model(s)\n"
        "            if (result /= keep_going) exit evolve_loop",
        "            result = finish_model(s)\n"
        "            if (result == keep_going .or. result == terminate) then\n"
        "               call fm_phase_tap_relax_sub_current(s, 'step_done')\n"
        "            end if\n"
        "            if (result /= keep_going) exit evolve_loop",
    ),
    (
        "         if (restore_at_end) call restore_stuff",
        "         call fm_phase_tap_relax_sub_current(s, 'end_pre_restore')\n"
        "         if (restore_at_end) call restore_stuff",
    ),
    (
        "         s% timestep_hold = -100\n"
        "         s% model_number_for_last_retry = -100",
        "         s% timestep_hold = -100\n"
        "         s% model_number_for_last_retry = -100\n"
        "         call fm_phase_tap_relax_sub_current(s, 'end_post_restore')",
    ),
)

REMOVE_SHELLS_EDITS: FileEdits = (
    (
        "      module remove_shells\n\n      use star_private_def",
        "      module remove_shells\n\n"
        "      use star_private_def\n"
        "      use star_utils, only: fm_phase_tap_relax_enter, &\n"
        "         fm_phase_tap_relax_exit, fm_phase_tap_relax_pop, &\n"
        "         fm_phase_tap_relax_sub  ! FLEXMESA_PHASE_TAP",
    ),
    (
        "         eps_nuc_factor = s% eps_nuc_factor",
        "         call fm_phase_tap_relax_enter(s, 'star_cut')\n"
        "         call fm_phase_tap_relax_sub(s, 'star_cut', 'cut_pre')\n"
        "         eps_nuc_factor = s% eps_nuc_factor",
    ),
    (
        "         ! restore have_mlt_vc\n"
        "         s% have_mlt_vc = save_have_mlt_vc",
        "         ! restore have_mlt_vc\n"
        "         s% have_mlt_vc = save_have_mlt_vc\n"
        "         call fm_phase_tap_relax_sub(s, 'star_cut', 'cut_zams_net')",
    ),
    (
        "         call do_relax_composition( &\n"
        "            id, s% job% num_steps_to_relax_composition, "
        "num_pts, species, xa, xq, ierr)\n"
        '         if (dbg) write(*,*) "check ierr", ierr\n'
        "         if (ierr /= 0) return\n"
        "         deallocate(xa)",
        "         call do_relax_composition( &\n"
        "            id, s% job% num_steps_to_relax_composition, "
        "num_pts, species, xa, xq, ierr)\n"
        '         if (dbg) write(*,*) "check ierr", ierr\n'
        "         if (ierr /= 0) call fm_phase_tap_relax_pop()\n"
        "         if (ierr /= 0) return\n"
        "         call fm_phase_tap_relax_sub("
        "s, 'star_cut', 'cut_post_comp')\n"
        "         deallocate(xa)",
    ),
    (
        "            call do_relax_angular_momentum( &\n"
        "               id, s% job% max_steps_to_relax_angular_momentum, "
        "num_pts, j_rot, xq, ierr)\n"
        '            if (dbg) write(*,*) "check ierr", ierr\n'
        "            if (ierr /= 0) return\n"
        "            deallocate(j_rot)",
        "            call do_relax_angular_momentum( &\n"
        "               id, s% job% max_steps_to_relax_angular_momentum, "
        "num_pts, j_rot, xq, ierr)\n"
        '            if (dbg) write(*,*) "check ierr", ierr\n'
        "            if (ierr /= 0) call fm_phase_tap_relax_pop()\n"
        "            if (ierr /= 0) return\n"
        "            call fm_phase_tap_relax_sub( &\n"
        "               s, 'star_cut', 'cut_post_jrot')\n"
        "            deallocate(j_rot)",
    ),
    (
        "         if (do_entropy) then\n"
        "            call do_relax_entropy( &\n"
        "               id, s% job% max_steps_to_relax_entropy, "
        "num_pts, entropy, xq, ierr)\n"
        '            if (dbg) write(*,*) "check ierr", ierr\n'
        "            if (ierr /= 0) return\n"
        "            deallocate(entropy)\n"
        "         end if",
        "         if (do_entropy) then\n"
        "            call do_relax_entropy( &\n"
        "               id, s% job% max_steps_to_relax_entropy, "
        "num_pts, entropy, xq, ierr)\n"
        '            if (dbg) write(*,*) "check ierr", ierr\n'
        "            if (ierr /= 0) call fm_phase_tap_relax_pop()\n"
        "            if (ierr /= 0) return\n"
        "            call fm_phase_tap_relax_sub( &\n"
        "               s, 'star_cut', 'cut_post_entropy')\n"
        "            deallocate(entropy)\n"
        "         end if",
    ),
    (
        "         s% need_to_setvars = .true.\n\n"
        "      end subroutine do_relax_to_star_cut",
        "         s% need_to_setvars = .true.\n"
        "         call fm_phase_tap_relax_sub( &\n"
        "            s, 'star_cut', 'cut_post_restore')\n"
        "         call fm_phase_tap_relax_exit(s, 'star_cut')\n\n"
        "      end subroutine do_relax_to_star_cut",
    ),
)


FILE_TARGETS: tuple[tuple[str, FileEdits], ...] = (
    ("star/private/star_utils.f90", STAR_UTILS_EDITS),
    ("star/job/run_star_support.f90", RUN_STAR_SUPPORT_EDITS),
    ("star/private/adjust_mesh.f90", ADJUST_MESH_EDITS),
    ("star/private/mesh_adjust.f90", MESH_ADJUST_EDITS),
    ("star/private/adjust_mesh_split_merge.f90", SPLIT_MERGE_EDITS),
    ("star/private/relax.f90", RELAX_EDITS),
    ("star/private/remove_shells.f90", REMOVE_SHELLS_EDITS),
)


def apply_edits(text: str, edits: FileEdits, label: str) -> str:
    """Apply unique anchor replacements idempotently."""
    if MARKER in text:
        return text
    for old, new in edits:
        count = text.count(old)
        if count != 1:
            raise ValueError(
                f"{label}: expected 1 match for {old!r}, got {count}"
            )
        text = text.replace(old, new)
    return text


def patch_tree(overlay: pathlib.Path) -> None:
    """Patch all phase-tap target files inside a private MESA overlay."""
    for rel, edits in FILE_TARGETS:
        path = overlay / rel
        if not path.is_file():
            raise FileNotFoundError(f"Missing overlay target: {path}")
        original = path.read_text(encoding="utf-8")
        patched = apply_edits(original, edits, rel)
        if patched != original:
            path.write_text(patched, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for patching a private MESA overlay directory."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        raise SystemExit("Usage: python phase_tap_patch.py <mesa-overlay-dir>")
    patch_tree(pathlib.Path(args[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
