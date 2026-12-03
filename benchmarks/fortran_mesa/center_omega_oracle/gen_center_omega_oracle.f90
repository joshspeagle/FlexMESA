! SPDX-License-Identifier: GPL-3.0-or-later
! Standalone MESA 26.4.1 reference oracle for center_omega_div_omega_crit
! left-to-right dq * omega / wc evaluation order, accumulation loop, and
! min(1d0, sum_x/sum_dq) with hard-coded wc = 3.0_dp and dp from const_def
! (star/private/report.f90:573-592, #881, #1031; does not evaluate
! omega_crit or get_Lrad_div_Ledd).
program gen_center_omega_oracle
   use const_def, only: dp
   implicit none

   integer, parameter :: nz = 3
   real(dp) :: dq(nz), omega(nz), target_dq, sum_x, sum_dq, wc, dx, avg
   integer :: k

   dq = [0.5_dp, 0.3_dp, 0.2_dp]
   omega = [1.0_dp, 2.0_dp, 3.0_dp]
   target_dq = 0.35_dp
   wc = 3.0_dp

   sum_x = 0.0_dp
   sum_dq = 0.0_dp
   do k = nz, 1, -1
      dx = dq(k) * omega(k) / wc
      if (sum_dq + dq(k) >= target_dq) then
         sum_x = sum_x + dx * (target_dq - sum_dq) / dq(k)
         sum_dq = target_dq
         exit
      end if
      sum_x = sum_x + dx
      sum_dq = sum_dq + dq(k)
   end do
   avg = min(1.0_dp, sum_x / sum_dq)

   write(*, '(A,Z16.16,1X,ES24.16E3)') 'center_omega_div_omega_crit=', avg, avg
end program gen_center_omega_oracle
