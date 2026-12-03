! SPDX-License-Identifier: GPL-3.0-or-later
! Standalone MESA 26.4.1 reference oracle for conv_time_scale
! (star/private/star_utils.f90:3700-3727, #1002, #1003, #1004, #1030).
program gen_conv_time_scale_oracle
   use const_def, only: dp
   use math_lib, only: pow2
   implicit none

   real(dp) :: dq0, dq1, alfa, beta, grav, rho, peos, chit, chirho, brunt_b
   real(dp) :: rho_face, peos_face, chit_face, chirho_face
   real(dp) :: f_left, brunt_n2, tau_conv

   dq0 = 0.5_dp
   dq1 = 0.5_dp
   alfa = dq0 / (dq0 + dq1)
   beta = 1.0_dp - alfa

   grav = 3.0_dp
   rho = 0.3_dp
   peos = 1.7_dp
   chit = 2.9_dp
   chirho = 2.3_dp
   brunt_b = 0.25_dp

   rho_face = alfa * rho + beta * rho
   peos_face = alfa * peos + beta * peos
   chit_face = alfa * chit + beta * chit
   chirho_face = alfa * chirho + beta * chirho

   ! star/private/star_utils.f90:3717 (strict left-to-right operand order)
   f_left = pow2(grav) * rho_face / peos_face * chit_face / chirho_face
   brunt_n2 = f_left * (brunt_b - (0.0_dp - 0.25_dp))
   tau_conv = 1.0_dp / sqrt(abs(brunt_n2))

   write(*, '(A,Z16.16,1X,ES24.16E3)') 'tau_conv=', tau_conv, tau_conv
end program gen_conv_time_scale_oracle
