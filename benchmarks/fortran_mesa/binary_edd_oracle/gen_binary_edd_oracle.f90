! SPDX-License-Identifier: GPL-3.0-or-later
! Standalone MESA 26.4.1 reference check for binary/private/binary_mdot.f90
! Eddington denominator operand order and adjust_mdots radiation correction
! (#1009, #1042).
program gen_binary_edd_oracle
   use const_def, only: dp, pi4, standard_cgrav, clight, Msun, secyer
   use math_lib, only: pow2
   implicit none

   real(dp) :: a, one_m_a2, z1, z2, r_isco, eq_mass, m_pm, surface_h1
   real(dp) :: m_eff, mdot_edd_eta, mdot_edd, w_tr, mdot_acc_raw
   real(dp) :: accretion_luminosity, component_mdot_accretor

   a = 1.0_dp
   one_m_a2 = max(0.0_dp, 1.0_dp - a * a)
   z1 = 1.0_dp + one_m_a2**(1.0_dp / 3.0_dp) * &
      ((1.0_dp + a)**(1.0_dp / 3.0_dp) + (1.0_dp - a)**(1.0_dp / 3.0_dp))
   z2 = sqrt(3.0_dp * pow2(a) + pow2(z1))
   r_isco = 3.0_dp + z2 - sqrt(max(0.0_dp, (3.0_dp - z1) * (3.0_dp + z1 + 2.0_dp * z2)))
   eq_mass = (10.0_dp * Msun) * sqrt(r_isco / 6.0_dp)

   m_pm = 10.166772267148604_dp * Msun
   surface_h1 = 0.69999960709523112_dp
   w_tr = -1.0e-5_dp * (Msun / secyer)

   ! binary/private/binary_mdot.f90:460-461, 472-473
   m_eff = min(m_pm, sqrt(6.0_dp) * eq_mass)
   mdot_edd_eta = 1.0_dp - sqrt(1.0_dp - pow2(m_eff / (3.0_dp * eq_mass)))
   mdot_edd = pi4 * standard_cgrav * m_pm / &
      (clight * 0.2_dp * (1.0_dp + surface_h1) * mdot_edd_eta)

   ! binary/private/binary_mdot.f90:581-592
   mdot_acc_raw = min(-w_tr, mdot_edd)
   accretion_luminosity = mdot_edd_eta * mdot_acc_raw * clight * clight
   component_mdot_accretor = (1.0_dp - mdot_edd_eta) * mdot_acc_raw

   write(*, '(A,Z16.16,1X,ES24.16E3)') 'mdot_edd_eta=', mdot_edd_eta, mdot_edd_eta
   write(*, '(A,Z16.16,1X,ES24.16E3)') 'mdot_edd=', mdot_edd, mdot_edd
   write(*, '(A,Z16.16,1X,ES24.16E3)') 'accretion_luminosity=', accretion_luminosity, accretion_luminosity
   write(*, '(A,Z16.16,1X,ES24.16E3)') 'component_mdot_accretor=', component_mdot_accretor, component_mdot_accretor
end program gen_binary_edd_oracle
