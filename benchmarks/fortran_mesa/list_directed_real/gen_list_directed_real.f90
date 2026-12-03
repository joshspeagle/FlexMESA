! SPDX-License-Identifier: GPL-3.0-or-later
! Standalone Fortran 2008 oracle for GNU Fortran list-directed real(dp) output
! matching star/test_suite/rsp_check_2nd_crossing/src/run_star_extras.f90:193-194 (#1022).
program gen_list_directed_real
   use, intrinsic :: iso_fortran_env, only: int64, real64
   implicit none

   integer, parameter :: n_cases = 20
   integer(int64), parameter :: bits(n_cases) = [ &
      int(Z'0000000000000000', int64), & !  0.0
      int(Z'8000000000000000', int64), & ! -0.0 (prints unsigned under -fno-sign-zero)
      int(Z'0000000000000001', int64), & !  5.0e-324 (subnormal min positive)
      int(Z'2B2BFF2EE48E0530', int64), & !  1.0e-100
      int(Z'AB2BFF2EE48E0530', int64), & ! -1.0e-100
      int(Z'3F1A36E2EB1C432D', int64), & !  1.0e-4
      int(Z'3FB9999999999999', int64), & !  0.09999999999999999 (below 0.1 boundary)
      int(Z'3FB999999999999A', int64), & !  0.1
      int(Z'BFB999999999999A', int64), & ! -0.1
      int(Z'3FEFFFFFFFFFFFFF', int64), & !  0.99999999999999989 (below 1.0 boundary)
      int(Z'3FF0000000000000', int64), & !  1.0
      int(Z'40B4D11D65F0B382', int64), & !  5329.114836734605
      int(Z'C0B4D11D65F0B382', int64), & ! -5329.114836734605
      int(Z'4341C37937E08000', int64), & !  1.0e16
      int(Z'4376345785D89FFF', int64), & !  9.999999999999998e16 (below 1e17 boundary)
      int(Z'4376345785D8A000', int64), & !  1.0e17
      int(Z'C376345785D8A000', int64), & ! -1.0e17
      int(Z'7FF0000000000000', int64), & ! +Inf
      int(Z'FFF0000000000000', int64), & ! -Inf
      int(Z'7FF8000000000000', int64)  & !  quiet NaN
   ]

   integer :: i, modnum
   real(real64) :: val, teff, lum

   do i = 1, n_cases
      val = transfer(bits(i), 0.0_real64)
      write(*,'(a,z16.16)') '# ieee64 0x', bits(i)
      write(*,*) val
   end do

   modnum = 2138
   teff = transfer(int(Z'40B1D52C3F2ABC20', int64), 0.0_real64)
   lum = transfer(int(Z'40B395498B622579', int64), 0.0_real64)
   write(*,'(a,i0,a,z16.16,a,z16.16)') &
      '# call_line modnum=', modnum, ' Teff=0x', transfer(teff, 0_int64), &
      ' L=0x', transfer(lum, 0_int64)
   write(*,*) 'call star_do1_rsp_build model Teff L', modnum, teff, lum
end program gen_list_directed_real
