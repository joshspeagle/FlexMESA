! SPDX-License-Identifier: GPL-3.0-or-later
! Generate MESA 26.4.1 IEEE-754 binary64 hex oracles for drag energy
! (`star/private/hydro_energy.f90:281-302`) and drag acceleration
! (`star/private/hydro_momentum.f90:400,424-428`) via libauto_diff.a.
program gen_drag_oracle
   use iso_fortran_env, only: int64
   use const_def, only: dp
   use const_lib, only: const_init
   use math_lib, only: math_init, log10
   use auto_diff, only: auto_diff_real_star_order1, assignment(=), operator(*), operator(/), operator(+), operator(-)
   implicit none

   character(len=512) :: mesa_dir_arg
   integer :: ierr
   integer(int64), parameter :: dt_bits = int(z'40485d31b7d3fb43', int64)
   real(dp) :: dt, plain_c1, plain_m1, log_total
   type(auto_diff_real_star_order1) :: v0, v1, drag_force, drag_energy, drag

   call get_environment_variable('MESA_DIR', mesa_dir_arg)
   if (len_trim(mesa_dir_arg) == 0) mesa_dir_arg = '../../../..'
   call const_init(mesa_dir_arg, ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()

   dt = transfer(dt_bits, 0.0_dp)

   v0 = 0.0_dp
   v0%val = 1.26d7
   v0%d1Array(1) = 1.0_dp
   v1 = 0.0_dp
   v1%val = 1.26125d7
   v1%d1Array(2) = 1.0_dp
   drag_force = 1.0_dp * v0 / dt
   drag_energy = 0.5_dp * v0 * drag_force
   drag_force = 1.0_dp * v1 / dt
   drag_energy = drag_energy + 0.5_dp * v1 * drag_force
   log_total = log10(max(1.0d-40, abs(drag_energy%val * 1.0d29)))
   plain_c1 = 0.5_dp * 1.26d7 * (1.0_dp * 1.26d7 / dt) + 0.5_dp * 1.26125d7 * (1.0_dp * 1.26125d7 / dt)
   write(*, '(a,1x,z16.16)') 'energy_c1_val  ', transfer(drag_energy%val, 0_int64)
   write(*, '(a,1x,z16.16)') 'energy_c1_plain', transfer(plain_c1, 0_int64)
   write(*, '(a,1x,z16.16)') 'log_total_c1   ', transfer(log_total, 0_int64)

   v0%val = -1.2575d7
   v1%val = 1.26625d7
   drag_force = 0.35_dp * v0 / dt
   drag_energy = 0.5_dp * v0 * drag_force
   drag_force = 0.35_dp * v1 / dt
   drag_energy = drag_energy + 0.5_dp * v1 * drag_force
   write(*, '(a,1x,z16.16)') 'energy_c35_val ', transfer(drag_energy%val, 0_int64)

   v0%val = 1.26d7
   drag = -(1.0_dp * v0 / dt)
   plain_m1 = -(1.0_dp * 1.26d7) / dt
   write(*, '(a,1x,z16.16)') 'mom_c1_val     ', transfer(drag%val, 0_int64)
   write(*, '(a,1x,z16.16)') 'mom_c1_plain   ', transfer(plain_m1, 0_int64)

   v0%val = -1.2575d7
   drag = -(0.35_dp * v0 / dt)
   write(*, '(a,1x,z16.16)') 'mom_c35_val    ', transfer(drag%val, 0_int64)
end program gen_drag_oracle
