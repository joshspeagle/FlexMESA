! SPDX-License-Identifier: GPL-3.0-or-later
! Generate MESA 26.4.1 IEEE-754 binary64 hex oracles for Kjeldsen surface
! correction (`astero/private/astero_support.f90:182-215, 655-687`) and
! r01/r10 frequency ratios + uncertainties (`astero/private/astero_support.f90:393-416`).
program gen_astero_surface_ratios_oracle
   use iso_fortran_env, only: int64
   use const_def, only: dp
   use const_lib, only: const_init
   use math_lib, only: math_init
   use astero_surface_ratios_kernels, only: eval_kjeldsen_kernel, eval_ratios_kernel
   implicit none

   character(len=512) :: mesa_dir_arg
   integer :: i, ierr

   ! `astero/test_suite/example_astero/inlist_astero_search_controls:72-86,326`
   ! plus `star/defaults/controls.defaults:7875-7876`.
   integer, parameter :: nl0_ex = 9
   real(dp) :: obs_ex(nl0_ex), mod_ex(nl0_ex)
   real(dp) :: dnu_mod, corr_r, a_div_r

   ! `astero/test_suite/fast_from_file/inlist_astero_search_controls:62-93`.
   integer, parameter :: nl0_ff = 6, nl1_ff = 7, n_rat = 4
   real(dp) :: l0_ff(nl0_ff), s0_ff(nl0_ff), l1_ff(nl1_ff), s1_ff(nl1_ff)
   real(dp) :: r01(n_rat), sr01(n_rat), r10(n_rat), sr10(n_rat)

   call get_environment_variable('MESA_DIR', mesa_dir_arg)
   if (len_trim(mesa_dir_arg) == 0) mesa_dir_arg = '../../..'
   call const_init(mesa_dir_arg, ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()

   obs_ex = [ &
      799.70d0, 855.30d0, 909.92d0, 965.16d0, 1021.81d0, &
      1078.97d0, 1135.32d0, 1192.12d0, 1250.12d0]
   mod_ex = obs_ex - 1.75d0
   call eval_kjeldsen_kernel( &
      nl0_ex, obs_ex, mod_ex, 56.28d0, 1010.0d0, 134.91d0, 3078.0d0, 4.25d0, &
      dnu_mod, corr_r, a_div_r)

   write(*, '(a,1x,z16.16,1x,e24.16)') 'kjeldsen_dnu_mod', transfer(dnu_mod, 0_int64), dnu_mod
   write(*, '(a,1x,z16.16,1x,e24.16)') 'kjeldsen_r      ', transfer(corr_r, 0_int64), corr_r
   write(*, '(a,1x,z16.16,1x,e24.16)') 'kjeldsen_a_div_r', transfer(a_div_r, 0_int64), a_div_r

   l0_ff = [3223.0092d0, 3373.5686d0, 3524.4001d0, 3675.2321d0, 3826.1363d0, 3977.6098d0]
   s0_ff = 0.2d0
   l1_ff = [3142.8886d0, 3293.3513d0, 3444.3341d0, 3595.1199d0, 3746.1932d0, 3897.3967d0, 4049.0662d0]
   s1_ff = 0.2d0
   call eval_ratios_kernel( &
      nl0_ff, nl1_ff, l0_ff, s0_ff, l1_ff, s1_ff, 1, 2, n_rat, &
      r01, sr01, r10, sr10)

   do i = 1, n_rat
      write(*, '(a,i1,1x,z16.16,1x,e24.16)') 'r01_', i, transfer(r01(i), 0_int64), r01(i)
      write(*, '(a,i1,1x,z16.16,1x,e24.16)') 'r01_sig_', i, transfer(sr01(i), 0_int64), sr01(i)
      write(*, '(a,i1,1x,z16.16,1x,e24.16)') 'r10_', i, transfer(r10(i), 0_int64), r10(i)
      write(*, '(a,i1,1x,z16.16,1x,e24.16)') 'r10_sig_', i, transfer(sr10(i), 0_int64), sr10(i)
   end do
end program gen_astero_surface_ratios_oracle
