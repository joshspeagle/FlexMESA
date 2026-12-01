! SPDX-License-Identifier: GPL-3.0-or-later
!
! Reference values of MESA 26.4.1's get_kap with op_mono_method = 'mombarg'
! (#286, P2).
!
! Runs the call sequence of calls.tsv (make_calls.py) through MESA's own
! compiled star module kap_support (star/private/kap_support.f90):
!   - `grid <mix>`: kap_lib::call_compute_kappa_grid_mombarg for the mixture,
!     as star/private/micro.f90:136-148 does;
!   - `call <k> <logT> <logRho> <mix>`: for cell k,
!       * frac_op_mono(s, logRho, logT) (:138-201): val, d1val1, d1val2;
!       * the standard opacity kap_lib::kap_get with the same handle and
!         arguments get_kap passes it (:484-489): kap, dlnkap_dlnd, dlnkap_dlnT;
!       * get_kap itself (:204-524): ierr, kap, dlnkap_dlnd, dlnkap_dlnT.
! The star is a bare star_info holding only what get_kap reads, with the
! op_mono controls of star/1.4M_ms_op_mono (high_logT_op_mono_full_off = 6.3,
! high_logT_op_mono_full_on = 5.8, low limits at their -99 defaults) and the
! case's &kap controls (inlist_kap). lnfree_e = 0 and eta = -5, with zero
! derivatives, for every call (they enter only the Compton opacity).
!
! Reals are read and written as IEEE-754 bit patterns (Z16).
!
! Usage: gen_get_kap_oracle <master_grid.txt> <calls.tsv> <inlist_kap> <out.tsv>

program gen_get_kap_oracle

   use, intrinsic :: iso_fortran_env, only: int64, compiler_version
   use const_def, only: dp
   use const_lib, only: const_init
   use math_lib, only: math_init
   use chem_def, only: chem_isos, num_chem_isos
   use chem_lib, only: chem_init, chem_get_iso_id
   use kap_def, only: num_kap_fracs
   use kap_lib, only: kap_init, alloc_kap_handle_using_inlist, call_load_op_master, &
      call_compute_kappa_grid_mombarg, kap_get
   use star_def, only: star_info
   use auto_diff, only: auto_diff_real_2var_order1
   use kap_support, only: get_kap, frac_op_mono

   implicit none

   integer, parameter :: nspec = 10, nel = 17, max_mix = 2000, nz = 3000
   character(len=4), parameter :: spec_names(nspec) = [character(len=4) :: &
      'h1', 'he3', 'he4', 'c12', 'n14', 'o16', 'ne20', 'mg24', 'fe56', 'ni58']

   type(star_info), pointer :: s
   type(auto_diff_real_2var_order1) :: beta
   character(len=4096) :: grid_path, calls_path, inlist_path, out_path, mesa_dir
   character(len=512) :: sdk_ver, grid_sha
   character(len=1024) :: line
   character(len=64) :: tag
   integer :: ierr, ierr_std, uin, uout, ios, i, k, mix_id, ncall, ngrid, handle, nbad
   real(dp) :: xa_mix(nspec, max_mix), zbar_mix(max_mix), fk(nel), logT, logRho
   real(dp) :: kap_fracs(num_kap_fracs), dlnkap_dxa(nspec)
   real(dp) :: kap_std, dlnd_std, dlnT_std, kap, dlnd, dlnT

   if (command_argument_count() /= 4) stop 'usage: gen_get_kap_oracle grid calls inlist_kap out'
   call get_command_argument(1, grid_path)
   call get_command_argument(2, calls_path)
   call get_command_argument(3, inlist_path)
   call get_command_argument(4, out_path)
   call get_environment_variable('MESA_DIR', mesa_dir)
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('MASTER_GRID_SHA256', grid_sha)
   if (len_trim(grid_sha) == 0) grid_sha = 'unknown'

   call const_init(trim(mesa_dir), ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()
   call chem_init('isotopes.data', ierr)
   if (ierr /= 0) stop 'chem_init failed'
   call kap_init(.false., '', ierr)
   if (ierr /= 0) stop 'kap_init failed'
   handle = alloc_kap_handle_using_inlist(trim(inlist_path), ierr)
   if (ierr /= 0) stop 'alloc_kap_handle_using_inlist failed'

   ! The parts of star_info that get_kap reads.
   allocate (s)
   s% species = nspec
   s% nz = nz
   allocate (s% chem_id(nspec), s% net_iso(num_chem_isos), s% kap_frac_op_mono(nz))
   s% net_iso = 0
   do i = 1, nspec
      s% chem_id(i) = chem_get_iso_id(trim(spec_names(i)))
      if (s% chem_id(i) <= 0) stop 'unknown species'
      s% net_iso(s% chem_id(i)) = i
   end do
   s% kap_handle = handle
   s% doing_timing = .false.
   s% use_simple_es_for_kap = .false.
   s% use_other_kap = .false.
   s% solver_test_kap_partials = .false.
   s% report_ierr = .false.
   s% op_mono_method = 'mombarg'
   s% high_logT_op_mono_full_off = 6.3d0
   s% high_logT_op_mono_full_on = 5.8d0
   s% low_logT_op_mono_full_off = -99d0
   s% low_logT_op_mono_full_on = -99d0

   call call_load_op_master(trim(grid_path), ierr)
   if (ierr /= 0) stop 'call_load_op_master failed'

   open (newunit=uout, file=trim(out_path), status='replace', action='write')
   write (uout, '(A)') '# FlexMESA reference values of MESA 26.4.1 get_kap with op_mono_method = ''mombarg'' (#286, P2)'
   write (uout, '(A)') '# mesa_version: r26.4.1'
   write (uout, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write (uout, '(A)') '# routines: kap_support::frac_op_mono (star/private/kap_support.f90:138-201),'
   write (uout, '(A)') '#   kap_lib::kap_get (kap/public/kap_lib.f90:161-), kap_support::get_kap (star/private/kap_support.f90:204-524)'
   write (uout, '(A)') '# mesasdk_version: '//trim(sdk_ver)
   write (uout, '(A)') '# compiler: '//compiler_version()
   write (uout, '(A)') '# master_grid: OP_mono_master_grid_MESA_emesh.txt, sha256 '//trim(grid_sha)
   write (uout, '(A)') '# controls: high_logT_op_mono_full_off = 6.3, high_logT_op_mono_full_on = 5.8, low = -99; &kap from inlist_kap'
   write (uout, '(A)') '# rows: call <n> <k> <beta val> <beta d1val1> <beta d1val2> <ierr_std> <kap_std> <dlnd_std> <dlnT_std>'
   write (uout, '(A)') '#   <ierr> <kap> <dlnkap_dlnd> <dlnkap_dlnT>'

   open (newunit=uin, file=trim(calls_path), status='old', action='read')
   ncall = 0
   ngrid = 0
   nbad = 0
   do
      read (uin, '(A)', iostat=ios) line
      if (ios /= 0) exit
      if (line(1:1) == '#') cycle
      tag = field(line, 1)
      select case (trim(tag))
      case ('mix')
         mix_id = int_field(line, 2)
         if (mix_id < 1 .or. mix_id > max_mix) stop 'mix id out of range'
         zbar_mix(mix_id) = hex_real(field(line, 3))
         do i = 1, nspec
            xa_mix(i, mix_id) = hex_real(field(line, 3 + i))
         end do
      case ('grid')
         mix_id = int_field(line, 2)
         call make_fk(xa_mix(:, mix_id), fk)
         ngrid = ngrid + 1
         ierr = 0
         call call_compute_kappa_grid_mombarg(fk, ierr)
         if (ierr /= 0) stop 'call_compute_kappa_grid_mombarg failed'
      case ('call')
         k = int_field(line, 2)
         logT = hex_real(field(line, 3))
         logRho = hex_real(field(line, 4))
         mix_id = int_field(line, 5)
         ncall = ncall + 1
         beta = frac_op_mono(s, logRho, logT)
         ierr_std = 0
         kap_std = 0
         dlnd_std = 0
         dlnT_std = 0
         call kap_get(handle, nspec, s% chem_id, s% net_iso, xa_mix(:, mix_id), &
            logRho, logT, 0d0, 0d0, 0d0, -5d0, 0d0, 0d0, &
            kap_fracs, kap_std, dlnd_std, dlnT_std, dlnkap_dxa, ierr_std)
         ierr = 0
         kap = 0
         dlnd = 0
         dlnT = 0
         call get_kap(s, k, zbar_mix(mix_id), xa_mix(:, mix_id), logRho, logT, &
            0d0, 0d0, 0d0, -5d0, 0d0, 0d0, &
            kap_fracs, kap, dlnd, dlnT, ierr)
         if (ierr /= 0) nbad = nbad + 1
         write (uout, '(a,i0,a,i0,3(a,z16.16),a,i0,3(a,z16.16),a,i0,3(a,z16.16))') &
            'call'//char(9), ncall, char(9), k, &
            char(9), beta% val, char(9), beta% d1val1, char(9), beta% d1val2, &
            char(9), ierr_std, char(9), kap_std, char(9), dlnd_std, char(9), dlnT_std, &
            char(9), ierr, char(9), kap, char(9), dlnd, char(9), dlnT
      case default
         stop 'unknown line in calls file'
      end select
   end do
   close (uin)
   close (uout)
   write (*, '(a,i0,a,i0,a,i0)') 'grids ', ngrid, ', calls ', ncall, ', get_kap ierr /= 0: ', nbad

contains

   ! fk as star/private/kap_support.f90:413-434 builds it.
   subroutine make_fk(xa, fk)
      real(dp), intent(in) :: xa(nspec)
      real(dp), intent(out) :: fk(nel)
      character(len=4) :: e_name
      integer :: i
      fk = 0
      do i = 1, nspec
         e_name = chem_isos% name(s% chem_id(i))
         if (e_name == 'h1')  fk(1)  =  xa(i)/ chem_isos% W(s% chem_id(i))
         if (e_name == 'he4') fk(2)  =  xa(i)/ chem_isos% W(s% chem_id(i))
         if (e_name == 'c12') fk(3)  =  xa(i)/ chem_isos% W(s% chem_id(i))
         if (e_name == 'n14') fk(4)  =  xa(i)/ chem_isos% W(s% chem_id(i))
         if (e_name == 'o16') fk(5)  =  xa(i)/ chem_isos% W(s% chem_id(i))
         if (e_name == 'ne20')fk(6)  =  xa(i)/ chem_isos% W(s% chem_id(i))
         if (e_name == 'na23')fk(7)  =  xa(i)/ chem_isos% W(s% chem_id(i))
         if (e_name == 'mg24')fk(8)  =  xa(i)/ chem_isos% W(s% chem_id(i))
         if (e_name == 'al27')fk(9)  =  xa(i)/ chem_isos% W(s% chem_id(i))
         if (e_name == 'si28')fk(10) =  xa(i)/ chem_isos% W(s% chem_id(i))
         if (e_name == 's32') fk(11) =  xa(i)/ chem_isos% W(s% chem_id(i))
         if (e_name == 'ar40')fk(12) =  xa(i)/ chem_isos% W(s% chem_id(i))
         if (e_name == 'ca40')fk(13) =  xa(i)/ chem_isos% W(s% chem_id(i))
         if (e_name == 'cr52')fk(14) =  xa(i)/ chem_isos% W(s% chem_id(i))
         if (e_name == 'mn55')fk(15) =  xa(i)/ chem_isos% W(s% chem_id(i))
         if (e_name == 'fe56')fk(16) =  xa(i)/ chem_isos% W(s% chem_id(i))
         if (e_name == 'ni58')fk(17) =  xa(i)/ chem_isos% W(s% chem_id(i))
      end do
      fk = fk / sum(fk)
   end subroutine make_fk

   ! Field n (1-based) of a tab-separated line.
   function field(line, n) result(f)
      character(len=*), intent(in) :: line
      integer, intent(in) :: n
      character(len=64) :: f
      integer :: pos, nxt, j
      pos = 1
      do j = 1, n - 1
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

   ! Field n of a tab-separated line, read as an integer.
   integer function int_field(line, n)
      character(len=*), intent(in) :: line
      integer, intent(in) :: n
      character(len=64) :: f
      f = field(line, n)
      read (f, *) int_field
   end function int_field

   ! A double from its 16-digit hexadecimal bit pattern.
   real(dp) function hex_real(h)
      character(len=*), intent(in) :: h
      integer(int64) :: b
      character(len=64) :: hh
      hh = h
      read (hh, '(z16)') b
      hex_real = transfer(b, 1d0)
   end function hex_real

end program gen_get_kap_oracle
