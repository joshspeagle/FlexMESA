! SPDX-License-Identifier: GPL-3.0-or-later
! Kernel procedures compiled in a separate translation unit from caller
! literals so gfortran emits the exact module-call SSE2 operation order used
! by `astero/private/astero_support.f90`.
module astero_surface_ratios_kernels
   use const_def, only: dp
   use math_lib, only: pow, pow2
   implicit none

contains

   ! Transcribes `init_obs_data` (`astero/private/astero_support.f90:655-687`)
   ! followed by `get_one_el_info` (`astero/private/astero_support.f90:182-215`).
   subroutine eval_kjeldsen_kernel( &
         nl0, obs, model_freq, delta_nu, nu_max, delta_nu_sun, nu_max_sun, b, &
         delta_nu_model, correction_r, a_div_r)
      integer, intent(in) :: nl0
      real(dp), intent(in) :: obs(nl0), model_freq(nl0)
      real(dp), intent(in) :: delta_nu, nu_max, delta_nu_sun, nu_max_sun, b
      real(dp), intent(out) :: delta_nu_model, correction_r, a_div_r

      integer :: i, cnt, norders
      integer :: l0_n_obs(nl0)
      real(dp) :: range_f, nmax, avg_nu_obs, avg_radial_n, avg_nu_model
      real(dp) :: sum_1, sum_2, sum_3, correction_a

      range_f = obs(nl0) - obs(1)
      norders = int(range_f/delta_nu + 0.5d0) + 1
      nmax = (nu_max/delta_nu)*(delta_nu_sun/nu_max_sun)*22.6d0 - 1.6d0
      l0_n_obs(1) = int(nmax - (norders - 1)/2)
      do i = 2, norders
         l0_n_obs(i) = l0_n_obs(1) + int((obs(i) - obs(1))/delta_nu + 0.5d0)
      end do

      cnt = 0
      sum_1 = 0
      sum_2 = 0
      do i = 1, nl0
         if (obs(i) < 0) cycle
         cnt = cnt + 1
         sum_1 = sum_1 + obs(i)
         sum_2 = sum_2 + l0_n_obs(i)
      end do
      avg_nu_obs = sum_1/cnt
      avg_radial_n = sum_2/cnt

      cnt = 0
      sum_1 = 0
      do i = 1, nl0
         if (obs(i) < 0) cycle
         cnt = cnt + 1
         sum_1 = sum_1 + model_freq(i)
      end do
      avg_nu_model = sum_1/cnt

      sum_1 = 0
      sum_2 = 0
      sum_3 = 0
      do i = 1, nl0
         if (obs(i) < 0) cycle
         sum_1 = sum_1 + (model_freq(i) - avg_nu_model)*(l0_n_obs(i) - avg_radial_n)
         sum_2 = sum_2 + pow2(l0_n_obs(i) - avg_radial_n)
         sum_3 = sum_3 + pow(obs(i)/nu_max, b)
      end do
      delta_nu_model = sum_1/sum_2
      correction_r = (b - 1)/(b*avg_nu_model/avg_nu_obs - delta_nu_model/delta_nu)
      correction_a = min(0d0, avg_nu_obs - correction_r*avg_nu_model)*nl0/sum_3
      a_div_r = correction_a/correction_r
   end subroutine eval_kjeldsen_kernel

   ! Transcribes `get_frequency_ratios` (`astero/private/astero_support.f90:393-416`).
   subroutine eval_ratios_kernel( &
         nl0, nl1, l0, s0, l1, s1, l0_first, l1_first, n, &
         r01, sigmas_r01, r10, sigmas_r10)
      integer, intent(in) :: nl0, nl1, l0_first, l1_first, n
      real(dp), intent(in) :: l0(nl0), s0(nl0), l1(nl1), s1(nl1)
      real(dp), intent(out) :: r01(n), sigmas_r01(n), r10(n), sigmas_r10(n)

      integer :: i, i0, i1
      real(dp) :: d01, d10, sd01, sd10, dnu, sdnu

      do i = 1, n
         i0 = i + l0_first
         i1 = i + l1_first
         d01 = (l0(i0 - 1) - 4*l1(i1 - 1) + 6*l0(i0) - 4*l1(i1) + l0(i0 + 1))/8d0
         r01(i) = d01/(l1(i1) - l1(i1 - 1))
         d10 = -(l1(i1 - 1) - 4*l0(i0) + 6*l1(i1) - 4*l0(i0 + 1) + l1(i1 + 1))/8d0
         r10(i) = d10/(l0(i0 + 1) - l0(i0))

         sd01 = sqrt(pow2(s0(i0 - 1)) + pow2(4*s1(i1 - 1)) + &
            pow2(6*s0(i0)) + pow2(4*s1(i1)) + pow2(s0(i0 + 1)))/8d0
         dnu = l1(i1) - l1(i1 - 1)
         sdnu = sqrt(pow2(s1(i1)) + pow2(s1(i1 - 1)))
         sigmas_r01(i) = sqrt(pow2(sd01/dnu) + pow2(sdnu*d01/(dnu*dnu)))

         sd10 = sqrt(pow2(s1(i1 - 1)) + pow2(4*s0(i0)) + &
            pow2(6*s1(i1)) + pow2(4*s0(i0 + 1)) + pow2(s1(i1 + 1)))/8d0
         dnu = l0(i0 + 1) - l0(i0)
         sdnu = sqrt(pow2(s0(i0 + 1)) + pow2(s0(i0)))
         sigmas_r10(i) = sqrt(pow2(sd10/dnu) + pow2(sdnu*d10/(dnu*dnu)))
      end do
   end subroutine eval_ratios_kernel

end module astero_surface_ratios_kernels
