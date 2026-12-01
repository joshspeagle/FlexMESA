! SPDX-License-Identifier: GPL-3.0-or-later
!
! Reference values of MESA 26.4.1's Mombarg OP mono opacity (#286, P2).
!
! Loads the Mombarg master grid with kap_lib::call_load_op_master and runs a
! call sequence (calls.tsv, from make_calls.py) through MESA's own compiled
! routines:
!   - `grid <mix>`: kap_lib::call_compute_kappa_grid_mombarg
!     (kap/public/kap_lib.f90:854-866 -> op_eval_mombarg::compute_kappa_grid,
!     kap/private/op_eval_mombarg.f90:847-931); writes the mixture fk(1:17) and
!     every lkap_ross_pcg(1:1648);
!   - `call <k> <logT> <logRho> <mix>`: kap_lib::call_compute_kappa_mombarg
!     (kap/public/kap_lib.f90:768-852) for cell k; writes the branch it takes
!     (worked out from kap_lib's public state before the call, with the same
!     tests as kap_lib.f90:807-841), ierr, kap, dlnkap_dlnT, dlnkap_dlnRho and
!     log_kap_rad_cell.
! The mixture vector fk is built from the mass fractions exactly as
! star/private/kap_support.f90:413-434 builds it: xa(i)/W for the 17 named
! species (names cut to character(len=4)), divided by sum(fk).
!
! Reals are read and written as IEEE-754 bit patterns (Z16).
!
! Usage: gen_mombarg_kap_oracle <master_grid.txt> <calls.tsv> <out.tsv>

program gen_mombarg_kap_oracle

   use, intrinsic :: iso_fortran_env, only: int64, compiler_version
   use const_def, only: dp
   use const_lib, only: const_init
   use math_lib, only: math_init
   use chem_def, only: chem_isos
   use chem_lib, only: chem_init, chem_get_iso_id
   use kap_lib, only: kap_init, alloc_kap_handle, call_load_op_master, &
      call_compute_kappa_grid_mombarg, call_compute_kappa_mombarg, &
      fk_pcg, fk_old, logT_cntr_old, logRho_cntr_old, lkap_ross_pcg, &
      initialize_fk_old

   implicit none

   integer, parameter :: nspec = 10, nel = 17, max_mix = 2000
   character(len=4), parameter :: spec_names(nspec) = [character(len=4) :: &
      'h1', 'he3', 'he4', 'c12', 'n14', 'o16', 'ne20', 'mg24', 'fe56', 'ni58']

   character(len=4096) :: grid_path, calls_path, out_path, mesa_dir
   character(len=512) :: sdk_ver, grid_sha
   character(len=1024) :: line
   character(len=64) :: tag
   integer :: chem_id(nspec), ierr, uin, uout, ios, i, k, mix_id, ncall, ngrid
   integer :: handle, nbranch(3), nierr
   real(dp) :: xa_mix(nspec, max_mix), zbar_mix(max_mix)
   real(dp) :: fk(nel), logT, logRho, kap, dlnkap_dlnT, dlnkap_dlnRho, log_kap_rad
   real(dp) :: delta, delta2
   character(len=1) :: branch

   if (command_argument_count() /= 3) stop 'usage: gen_mombarg_kap_oracle grid calls out'
   call get_command_argument(1, grid_path)
   call get_command_argument(2, calls_path)
   call get_command_argument(3, out_path)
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
   handle = alloc_kap_handle(ierr)
   if (ierr /= 0) stop 'alloc_kap_handle failed'
   do i = 1, nspec
      chem_id(i) = chem_get_iso_id(trim(spec_names(i)))
      if (chem_id(i) <= 0) stop 'unknown species'
   end do

   call call_load_op_master(trim(grid_path), ierr)
   if (ierr /= 0) stop 'call_load_op_master failed'

   open (newunit=uout, file=trim(out_path), status='replace', action='write')
   write (uout, '(A)') '# FlexMESA reference values of MESA 26.4.1 Mombarg OP mono opacity (#286, P2)'
   write (uout, '(A)') '# mesa_version: r26.4.1'
   write (uout, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write (uout, '(A)') '# routines: kap_lib::call_compute_kappa_grid_mombarg (kap/public/kap_lib.f90:854-866),'
   write (uout, '(A)') '#   kap_lib::call_compute_kappa_mombarg (kap/public/kap_lib.f90:768-852)'
   write (uout, '(A)') '# mesasdk_version: '//trim(sdk_ver)
   write (uout, '(A)') '# compiler: '//compiler_version()
   write (uout, '(A)') '# master_grid: OP_mono_master_grid_MESA_emesh.txt, sha256 '//trim(grid_sha)
   write (uout, '(A)') '# kap handle: kap defaults (include_electron_conduction = .true.)'
   write (uout, '(A)') '# rows: fk <grid> <slot> <hex> | grid <grid> <i> <lkap_ross_pcg hex> |'
   write (uout, '(A)') '#   call <n> <k> <branch C/I/F> <ierr> <kap> <dlnkap_dlnT> <dlnkap_dlnRho> <log_kap_rad>'

   open (newunit=uin, file=trim(calls_path), status='old', action='read')
   ncall = 0
   ngrid = 0
   nbranch = 0
   nierr = 0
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
         do i = 1, nel
            write (uout, '(a,i0,a,i0,a,z16.16)') 'fk'//char(9), ngrid, char(9), i, char(9), fk(i)
         end do
         do i = 1, size(lkap_ross_pcg)
            write (uout, '(a,i0,a,i0,a,z16.16)') 'grid'//char(9), ngrid, char(9), i, char(9), &
               lkap_ross_pcg(i)
         end do
      case ('call')
         k = int_field(line, 2)
         logT = hex_real(field(line, 3))
         logRho = hex_real(field(line, 4))
         mix_id = int_field(line, 5)
         call make_fk(xa_mix(:, mix_id), fk)
         ! The branch call_compute_kappa_mombarg takes (kap_lib.f90:807-841).
         ! Before its first call kap_lib has not yet zeroed fk_old
         ! (initialize_fk_old, :801-804), so delta2 = 1d99 then.
         delta = MAXVAL(ABS(fk - fk_pcg)/fk_pcg, MASK=fk_pcg > 0)
         if (initialize_fk_old) then
            delta2 = 1d99
         else
            delta2 = MAXVAL(ABS(fk - fk_old(k, :))/fk_old(k, :), MASK=fk_old(k, :) > 0)
            if (SUM(fk_old(k, :)) == 0) delta2 = 1d99
         end if
         if (delta > 1d-4) then
            if (delta2 > 1d-4 .or. ABS(logT - logT_cntr_old(k)) > 0.01d0 &
                .or. ABS(logRho - logRho_cntr_old(k)) > 0.1d0) then
               branch = 'C'
               nbranch(1) = nbranch(1) + 1
            else
               branch = 'I'
               nbranch(2) = nbranch(2) + 1
            end if
         else
            branch = 'F'
            nbranch(3) = nbranch(3) + 1
         end if
         ! Outputs upstream leaves unset keep these values (ierr /= 0).
         kap = 0
         dlnkap_dlnT = 0
         dlnkap_dlnRho = 0
         log_kap_rad = 0
         ierr = 0
         call call_compute_kappa_mombarg(handle, k, fk, logT, logRho, &
            zbar_mix(mix_id), 0d0, 0d0, 0d0, &
            kap, dlnkap_dlnT, dlnkap_dlnRho, log_kap_rad, ierr)
         ncall = ncall + 1
         if (ierr /= 0) nierr = nierr + 1
         write (uout, '(a,i0,a,i0,a,a,a,i0,4(a,z16.16))') 'call'//char(9), ncall, char(9), k, &
            char(9), branch, char(9), ierr, char(9), kap, char(9), dlnkap_dlnT, char(9), &
            dlnkap_dlnRho, char(9), log_kap_rad
      case default
         stop 'unknown line in calls file'
      end select
   end do
   close (uin)
   close (uout)
   write (*, '(a,i0,a,i0,a,3(i0,1x),a,i0)') 'grids ', ngrid, ', calls ', ncall, &
      ', branches C/I/F ', nbranch, ', ierr /= 0: ', nierr

contains

   ! fk as star/private/kap_support.f90:413-434 builds it.
   subroutine make_fk(xa, fk)
      real(dp), intent(in) :: xa(nspec)
      real(dp), intent(out) :: fk(nel)
      character(len=4) :: e_name
      integer :: i
      fk = 0
      do i = 1, nspec
         e_name = chem_isos% name(chem_id(i))
         if (e_name == 'h1')  fk(1)  =  xa(i)/ chem_isos% W(chem_id(i))
         if (e_name == 'he4') fk(2)  =  xa(i)/ chem_isos% W(chem_id(i))
         if (e_name == 'c12') fk(3)  =  xa(i)/ chem_isos% W(chem_id(i))
         if (e_name == 'n14') fk(4)  =  xa(i)/ chem_isos% W(chem_id(i))
         if (e_name == 'o16') fk(5)  =  xa(i)/ chem_isos% W(chem_id(i))
         if (e_name == 'ne20')fk(6)  =  xa(i)/ chem_isos% W(chem_id(i))
         if (e_name == 'na23')fk(7)  =  xa(i)/ chem_isos% W(chem_id(i))
         if (e_name == 'mg24')fk(8)  =  xa(i)/ chem_isos% W(chem_id(i))
         if (e_name == 'al27')fk(9)  =  xa(i)/ chem_isos% W(chem_id(i))
         if (e_name == 'si28')fk(10) =  xa(i)/ chem_isos% W(chem_id(i))
         if (e_name == 's32') fk(11) =  xa(i)/ chem_isos% W(chem_id(i))
         if (e_name == 'ar40')fk(12) =  xa(i)/ chem_isos% W(chem_id(i))
         if (e_name == 'ca40')fk(13) =  xa(i)/ chem_isos% W(chem_id(i))
         if (e_name == 'cr52')fk(14) =  xa(i)/ chem_isos% W(chem_id(i))
         if (e_name == 'mn55')fk(15) =  xa(i)/ chem_isos% W(chem_id(i))
         if (e_name == 'fe56')fk(16) =  xa(i)/ chem_isos% W(chem_id(i))
         if (e_name == 'ni58')fk(17) =  xa(i)/ chem_isos% W(chem_id(i))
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

end program gen_mombarg_kap_oracle
