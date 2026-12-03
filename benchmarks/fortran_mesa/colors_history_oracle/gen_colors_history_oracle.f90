! SPDX-License-Identifier: GPL-3.0-or-later
! Generate MESA 26.4.1 IEEE-754 binary64 hex oracles for colors history
! columns (`star/private/history.f90:280-294`, `star_utils.f90:2029-2043`).
program gen_colors_history_oracle
   use iso_fortran_env, only: int64
   use iso_c_binding, only: c_double
   use const_def, only: dp, Rsun
   use const_lib, only: const_init
   use math_lib, only: math_init, log10
   use colors_def, only: Colors_General_Info
   use colors_lib, only: colors_init, colors_shutdown, &
      alloc_colors_handle_using_inlist, free_colors_handle, colors_ptr, &
      colors_setup_tables, colors_setup_hooks, &
      how_many_colors_history_columns, data_for_colors_history_columns
   implicit none

   interface
      function c_log10(x) bind(C, name='log10') result(y)
         import :: c_double
         real(c_double), value :: x
         real(c_double) :: y
      end function c_log10
   end interface

   character(len=512) :: mesa_dir_arg
   integer :: ierr, handle, ncols
   type(Colors_General_Info), pointer :: cs
   character(len=80), allocatable :: names(:)
   real(dp), allocatable :: vals(:)
   real(dp) :: px, py, pz, min_mh, max_mh, mh

   call get_environment_variable('MESA_DIR', mesa_dir_arg)
   if (len_trim(mesa_dir_arg) == 0) mesa_dir_arg = '../../../..'
   call const_init(mesa_dir_arg, ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()
   call colors_init(.false., '', ierr)
   if (ierr /= 0) stop 'colors_init failed'
   handle = alloc_colors_handle_using_inlist('', ierr)
   if (ierr /= 0) stop 'alloc_colors_handle_using_inlist failed'
   call colors_ptr(handle, cs, ierr)
   if (ierr /= 0) stop 'colors_ptr failed'
   cs%use_colors = .true.
   call colors_setup_tables(handle, ierr)
   if (ierr /= 0) stop 'colors_setup_tables failed'
   call colors_setup_hooks(handle, ierr)
   if (ierr /= 0) stop 'colors_setup_hooks failed'

   ncols = how_many_colors_history_columns(handle)
   allocate(names(ncols), vals(ncols))

   ! Case 1: get_xyz_v1 (`test_photosphere_get_xyz_association_and_clamping_match_mesa_oracle`)
   px = min(1.0_dp, max(0.0_dp, 0.690501_dp))
   py = min(1.0_dp, max(0.0_dp, 0.000034_dp + 0.289301_dp))
   pz = min(1.0_dp, max(0.0_dp, 1.0_dp - (px + py)))
   min_mh = minval(cs%lu_meta)
   max_mh = maxval(cs%lu_meta)
   mh = max(min_mh, min(max_mh, log10((pz / px) / cs%z_over_x_ref)))
   call eval_and_dump('get_xyz_v1', 7175.0_dp, log10(115.0_dp), 40.0_dp * Rsun, mh, 649)

   ! Case 2: crmath_star (`test_colors_history_crmath_log10_matches_mesa_history_o_oracle`)
   px = min(1.0_dp, max(0.0_dp, 0.6901_dp))
   py = min(1.0_dp, max(0.0_dp, 0.2898_dp))
   pz = min(1.0_dp, max(0.0_dp, 1.0_dp - (px + py)))
   mh = max(min_mh, min(max_mh, log10((pz / px) / cs%z_over_x_ref)))
   call eval_and_dump('crmath_star', 7175.0_dp, log10(115.002_dp), 40.0_dp * Rsun, mh, 652)

   ! Case 3: colors_context_crmath vs libm (`test_colors_context_m_div_h_crmath_log10_matches_mesa_oracle`)
   mh = max(min_mh, min(max_mh, log10((0.0201_dp / 0.6934_dp) / cs%z_over_x_ref)))
   call eval_and_dump('ctx_crmath', 7175.0_dp, log10(115.0_dp), 40.0_dp * Rsun, mh, 1)
   mh = max(min_mh, min(max_mh, real(c_log10(real((0.0201_dp / 0.6934_dp) / cs%z_over_x_ref, c_double)), dp)))
   call eval_and_dump('ctx_libm', 7175.0_dp, log10(115.0_dp), 40.0_dp * Rsun, mh, 1)

   deallocate(names, vals)
   call free_colors_handle(handle)
   call colors_shutdown()

contains

   subroutine eval_and_dump(tag, teff, logg, rad, m_div_h, modnum)
      character(len=*), intent(in) :: tag
      real(dp), intent(in) :: teff, logg, rad, m_div_h
      integer, intent(in) :: modnum
      integer :: k
      integer(int64) :: bits
      names = 'unknown'
      vals = -1.0e99_dp
      call data_for_colors_history_columns( &
         teff, logg, rad, m_div_h, modnum, handle, ncols, names, vals, ierr)
      if (ierr /= 0) stop 'data_for_colors_history_columns failed'
      do k = 1, ncols
         select case (trim(names(k)))
         case ('Mag_bol', 'Flux_bol', 'Interp_rad', 'B', 'I', 'J', 'M', 'R', 'U', 'V')
            bits = transfer(vals(k), 0_int64)
            write (*, '(a,1x,a,1x,z16.16,1x,es25.17e3)') trim(tag), trim(names(k)), bits, vals(k)
         end select
      end do
   end subroutine eval_and_dump

end program gen_colors_history_oracle
