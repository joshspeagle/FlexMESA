! SPDX-License-Identifier: GPL-3.0-or-later
!
! Reference values of MESA 26.4.1's 'hu' OP mono radiative accelerations
! (#286, P4).
!
! Runs the call sequence of calls.tsv (make_calls.py) through MESA's own
! compiled routines:
!   - `rcall`: kap_lib::op_mono_get_radacc (kap/public/kap_lib.f90:482-514,
!     i.e. op_eval::eval_op_radacc, kap/private/op_eval.f90:67-242) for the
!     nine diffusion classes of star/radiative_levitation with Fe and Ni
!     selected (diffusion_min/max_Z_for_radaccel = 26/28), number fractions
!     X/A normalised as set1_g_rad_hu does (star/private/diffusion_procs.f90:
!     1627-1643), screening on;
!   - `srun`: diffusion_procs::setup_struct_info (:1042-1211, which calls
!     calc_g_rad_hu and set1_g_rad_hu, :1464-1685) on the cells of sdb.mod,
!     then diffusion_procs::update_rad_accel_face (:1687-1713), with
!     diffusion_max_T_for_radaccel = 1d7, min_T = 0, calculate_ionization
!     off and no smoothing. The star is a bare star_info with the case's net.
! The work arrays of `rcall` are allocated once and reused.
!
! Reals are read and written as IEEE-754 bit patterns (Z16). Per face, the
! row digest covers log10_g_rad(1:nc), g_rad(1:nc), rad_accel_face(1:m) and
! the updated rad_accel_face(1:m), each double as four 16-bit chunks:
! poly = mod(poly*65599 + chunk, 2147483647).
!
! Usage: gen_hu_radacc_oracle <mono_dir> <cache_file> <sdb.mod> <calls.tsv> <out.tsv>

program gen_hu_radacc_oracle

   use, intrinsic :: iso_fortran_env, only: int64, compiler_version
   use const_def, only: dp, msun
   use const_lib, only: const_init
   use math_lib
   use chem_def, only: chem_isos, num_chem_isos
   use chem_lib, only: chem_init, chem_get_iso_id
   use kap_lib, only: kap_init, load_op_mono_data, get_op_mono_params, op_mono_get_radacc
   use star_def, only: star_info
   use diffusion_procs, only: setup_struct_info, update_rad_accel_face

   implicit none

   integer, parameter :: nspec = 10, nc = 9, m = nc + 1, maxz = 5000
   character(len=4), parameter :: spec_names(nspec) = [character(len=4) :: &
      'h1', 'he3', 'he4', 'c12', 'n14', 'o16', 'ne20', 'mg24', 'fe56', 'ni58']
   integer, parameter :: class_of(nspec) = [1, 2, 2, 3, 4, 5, 6, 7, 8, 9]
   integer, parameter :: rep_of(nc) = [1, 3, 4, 5, 6, 7, 8, 9, 10]
   integer, parameter :: iz(nc) = [1, 2, 6, 7, 8, 10, 12, 26, 28]
   integer, parameter :: izk(2) = [26, 28]

   type(star_info), pointer :: s
   character(len=4096) :: mono_dir, cache_file, mod_path, calls_path, out_path, mesa_dir
   character(len=512) :: sdk_ver, arch_sha, mod_sha
   character(len=1024) :: line
   character(len=64) :: tag
   integer :: ierr, uin, uout, ios, i, k, nrc, nptot, ipe, nrad, nz, kmax, run_id, j, nl
   real(dp) :: A(m), xin(nc), fa(nc), fac(nc), tot, logT, logRho, flux, fe, g1, grl1(2), rf, mmsun, mstar
   real(dp) :: cells(16, maxz)
   real, pointer :: umesh(:), semesh(:), ff(:,:,:,:), ta(:,:,:,:), rs(:,:,:)
   real(dp), allocatable :: T(:), lnT(:), rho(:), lnd(:), L(:), r_face(:), dm(:), alfa(:), X(:,:), &
      zero_a(:), one_a(:), rho_face(:), T_face(:), fpr(:), dlnP(:), dlnTd(:), dlnR(:), Zc(:,:), &
      tq(:,:), xm_face(:), rad_accel(:,:), lg_rad(:,:), g_rad(:,:), rad_upd(:,:), X_init(:,:)
   integer :: class_arr(nspec), class_chem_id(nc)
   integer(int64) :: poly

   if (command_argument_count() /= 5) stop 'usage: gen_hu_radacc_oracle mono cache sdb.mod calls out'
   call get_command_argument(1, mono_dir)
   call get_command_argument(2, cache_file)
   call get_command_argument(3, mod_path)
   call get_command_argument(4, calls_path)
   call get_command_argument(5, out_path)
   call get_environment_variable('MESA_DIR', mesa_dir)
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('OP4STARS_ARCHIVE_SHA256', arch_sha)
   if (len_trim(arch_sha) == 0) arch_sha = 'unknown'
   call get_environment_variable('SDB_MOD_SHA256', mod_sha)
   if (len_trim(mod_sha) == 0) mod_sha = 'unknown'

   call const_init(trim(mesa_dir), ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()
   call chem_init('isotopes.data', ierr)
   if (ierr /= 0) stop 'chem_init failed'
   call kap_init(.false., '', ierr)
   if (ierr /= 0) stop 'kap_init failed'
   call load_op_mono_data(trim(mono_dir), trim(cache_file), ierr)
   if (ierr /= 0) stop 'load_op_mono_data failed'
   call get_op_mono_params(nptot, ipe, nrad)
   allocate (umesh(nptot), semesh(nptot), ff(nptot, ipe, 4, 4), ta(nptot, nrad, 4, 4), rs(nptot, 4, 4))

   allocate (s)
   s% species = nspec
   allocate (s% chem_id(nspec), s% net_iso(num_chem_isos), s% op_mono_factors(nspec))
   s% net_iso = 0
   do i = 1, nspec
      s% chem_id(i) = chem_get_iso_id(trim(spec_names(i)))
      if (s% chem_id(i) <= 0) stop 'unknown species'
      s% net_iso(s% chem_id(i)) = i
   end do
   s% op_mono_method = 'hu'
   do i = 1, nc
      class_chem_id(i) = s% chem_id(rep_of(i))
      A(i) = dble(chem_isos% Z_plus_N(class_chem_id(i)))
   end do
   A(m) = 0d0
   class_arr = class_of

   call read_model(trim(mod_path), mmsun, nz)
   mstar = mmsun*msun

   open (newunit=uout, file=trim(out_path), status='replace', action='write')
   write (uout, '(A)') '# FlexMESA reference values of MESA 26.4.1''s ''hu'' OP mono radiative accelerations (#286, P4)'
   write (uout, '(A)') '# mesa_version: r26.4.1'
   write (uout, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write (uout, '(A)') '# routines: kap_lib::op_mono_get_radacc (kap/public/kap_lib.f90:482-514),'
   write (uout, '(A)') '#   diffusion_procs::setup_struct_info, calc_g_rad_hu, set1_g_rad_hu, update_rad_accel_face'
   write (uout, '(A)') '#   (star/private/diffusion_procs.f90:1042-1211, 1464-1713)'
   write (uout, '(A)') '# mesasdk_version: '//trim(sdk_ver)
   write (uout, '(A)') '# compiler: '//compiler_version()
   write (uout, '(A)') '# op4stars: OP4STARS_1.3.tar.xz, sha256 '//trim(arch_sha)
   write (uout, '(A)') '# model: star/test_suite/radiative_levitation/sdb.mod, sha256 '//trim(mod_sha)
   write (uout, '(A)') '# classes: h1 he4 c12 n14 o16 ne20 mg24 fe56 ni58 (he3 in he4); selected Z 26, 28; screening on'
   write (uout, '(A)') '# rows: rc <n> <ierr> <g1> <grl1 Fe> <grl1 Ni>'
   write (uout, '(A)') '#   srun <id> <kmax> <nz> <mstar> | f <k> <T_face> <rho_face> <log10_g_rad Fe, Ni> <g_rad Fe, Ni>'
   write (uout, '(A)') '#   <rad_accel_face Fe, Ni> <updated rad_accel_face Fe, Ni> <row digest> | dall <id> <digest over k = 1..nz>'

   open (newunit=uin, file=trim(calls_path), status='old', action='read')
   nrc = 0
   do
      read (uin, '(A)', iostat=ios) line
      if (ios /= 0) exit
      if (line(1:1) == '#') cycle
      tag = field(line, 1)
      select case (trim(tag))
      case ('rcall')
         nrc = nrc + 1
         logT = hex_real(field(line, 2))
         logRho = hex_real(field(line, 3))
         flux = hex_real(field(line, 4))
         fe = hex_real(field(line, 5))
         do i = 1, nc
            xin(i) = hex_real(field(line, 5 + i))
         end do
         tot = 0
         do i = 1, nc
            fa(i) = xin(i)/A(i)
            tot = tot + fa(i)
         end do
         do i = 1, nc
            fa(i) = fa(i)/tot
         end do
         fac = 1d0
         fac(8) = fe
         g1 = 0; grl1 = 0; ierr = 0
         call op_mono_get_radacc(2, izk, nc, iz, fa, fac, flux, logT, logRho, .true., &
            g1, grl1, umesh, semesh, ff, ta, rs, ierr)
         write (uout, '(a,i0,a,i0,3(a,z16.16))') 'rc'//char(9), nrc, char(9), ierr, &
            char(9), g1, char(9), grl1(1), char(9), grl1(2)
      case ('srun')
         run_id = int_field(line, 2)
         rf = hex_real(field(line, 3))
         fe = hex_real(field(line, 4))
         s% op_mono_factors = 1d0
         s% op_mono_factors(9) = fe
         call do_srun()
      case default
         stop 'unknown line in calls file'
      end select
   end do
   close (uin)
   close (uout)
   write (*, '(a,i0)') 'rcalls ', nrc

contains

   subroutine do_srun()
      real(dp) :: xs
      if (allocated(T)) deallocate (T, lnT, rho, lnd, L, r_face, dm, alfa, X, zero_a, one_a, rho_face, &
         T_face, fpr, dlnP, dlnTd, dlnR, Zc, tq, xm_face, rad_accel, lg_rad, g_rad, rad_upd, X_init)
      allocate (T(nz), lnT(nz), rho(nz), lnd(nz), L(nz), r_face(nz + 1), dm(nz), alfa(nz), X(m, nz), &
         zero_a(nz), one_a(nz), rho_face(nz), T_face(nz), fpr(nz), dlnP(nz), dlnTd(nz), dlnR(nz), &
         Zc(m, nz), tq(nc, nz), xm_face(nz), rad_accel(m, nz), lg_rad(nc, nz), g_rad(nc, nz), &
         rad_upd(m, nz), X_init(nc, nz))
      zero_a = 0; one_a = 1; tq = 0
      do k = 1, nz
         lnd(k) = cells(1, k)
         lnT(k) = cells(2, k)
         T(k) = exp(lnT(k))
         rho(k) = exp(lnd(k))*rf
         r_face(k) = exp(cells(3, k))
         L(k) = cells(4, k)
         dm(k) = cells(5, k)*mstar
         X(:, k) = 0
         do j = 1, nspec
            X(class_of(j), k) = X(class_of(j), k) + cells(6 + j, k)
         end do
         xs = 0
         do i = 1, nc
            xs = xs + X(i, k)
         end do
         do i = 1, nc
            X(i, k) = X(i, k)/xs
            X_init(i, k) = X(i, k)
         end do
      end do
      r_face(nz + 1) = 0
      alfa(1) = 1
      do k = 2, nz
         alfa(k) = dm(k - 1)/(dm(k) + dm(k - 1))
      end do
      ierr = 0
      call setup_struct_info( &
         s, nz, 1, nz, nspec, nc, m, X, A, 1d-50, &
         zero_a, zero_a, zero_a, dm, dm, &
         one_a, one_a, T, lnT, rho, lnd, L, r_face, alfa, &
         class_arr, class_chem_id, .false., 0, &
         0d0, 1d7, 26, 28, &
         .true., rho_face, T_face, fpr, &
         dlnP, dlnTd, dlnR, &
         Zc, tq, xm_face, &
         rad_accel, lg_rad, g_rad, &
         kmax, ierr)
      if (ierr /= 0) stop 'setup_struct_info failed'
      rad_upd = rad_accel
      if (kmax > 0) call update_rad_accel_face(1, nz, nc, m, A, X_init, X, lg_rad, g_rad, rad_upd, kmax)
      write (uout, '(a,i0,a,i0,a,i0,a,z16.16)') 'srun'//char(9), run_id, char(9), kmax, char(9), nz, char(9), mstar
      nl = min(max(kmax + 1, 2), nz)
      do k = 1, nl
         poly = 0
         call dig(lg_rad(:, k), poly)
         call dig(g_rad(:, k), poly)
         call dig(rad_accel(:, k), poly)
         call dig(rad_upd(:, k), poly)
         write (uout, '(a,i0,10(a,z16.16),a,i0)') 'f'//char(9), k, char(9), T_face(k), char(9), rho_face(k), &
            char(9), lg_rad(8, k), char(9), lg_rad(9, k), char(9), g_rad(8, k), char(9), g_rad(9, k), &
            char(9), rad_accel(8, k), char(9), rad_accel(9, k), char(9), rad_upd(8, k), char(9), rad_upd(9, k), &
            char(9), poly
      end do
      poly = 0
      do k = 1, nz
         call dig(lg_rad(:, k), poly)
         call dig(g_rad(:, k), poly)
         call dig(rad_accel(:, k), poly)
         call dig(rad_upd(:, k), poly)
      end do
      write (uout, '(a,i0,a,i0)') 'dall'//char(9), run_id, char(9), poly
   end subroutine do_srun

   subroutine dig(v, poly)
      real(dp), intent(in) :: v(:)
      integer(int64), intent(inout) :: poly
      integer(int64) :: b, c
      integer :: i, q
      do i = 1, size(v)
         b = transfer(v(i), 0_int64)
         do q = 0, 3
            c = iand(ishft(b, -16*q), int(z'FFFF', int64))
            poly = mod(poly*65599_int64 + c, 2147483647_int64)
         end do
      end do
   end subroutine dig

   subroutine read_model(path, mm, n)
      character(len=*), intent(in) :: path
      real(dp), intent(out) :: mm
      integer, intent(out) :: n
      integer :: u, ios2, kk
      character(len=2048) :: l, la
      logical :: in_cells
      mm = 0; n = 0; in_cells = .false.
      open (newunit=u, file=path, status='old', action='read')
      do
         read (u, '(A)', iostat=ios2) l
         if (ios2 /= 0) exit
         if (.not. in_cells) then
            if (index(l, 'M/Msun') > 0) read (l(index(l, 'M/Msun') + 6:), *) mm
            la = adjustl(l)
            if (la(1:3) == 'lnd') in_cells = .true.
            cycle
         end if
         if (len_trim(l) == 0) exit
         n = n + 1
         if (n > maxz) stop 'too many cells'
         read (l, *) kk, cells(:, n)
      end do
      close (u)
   end subroutine read_model

   function field(line, n) result(f)
      character(len=*), intent(in) :: line
      integer, intent(in) :: n
      character(len=64) :: f
      integer :: pos, nxt, jj
      pos = 1
      do jj = 1, n - 1
         nxt = index(line(pos:), char(9))
         if (nxt == 0) stop 'short line in calls file'
         pos = pos + nxt
      end do
      nxt = index(line(pos:), char(9))
      if (nxt == 0) then
         f = line(pos:)
      else
         f = line(pos:pos + nxt - 2)
      end if
   end function field

   integer function int_field(line, n)
      character(len=*), intent(in) :: line
      integer, intent(in) :: n
      character(len=64) :: f
      f = field(line, n)
      read (f, *) int_field
   end function int_field

   real(dp) function hex_real(h)
      character(len=*), intent(in) :: h
      integer(int64) :: b
      character(len=64) :: hh
      hh = h
      read (hh, '(z16)') b
      hex_real = transfer(b, 1d0)
   end function hex_real

end program gen_hu_radacc_oracle
