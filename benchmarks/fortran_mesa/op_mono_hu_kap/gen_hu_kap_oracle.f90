! SPDX-License-Identifier: GPL-3.0-or-later
!
! Reference values of MESA 26.4.1's 'hu' OP monochromatic opacity (#286, P3).
!
! Runs the call sequence of calls.tsv (make_calls.py) through MESA's own
! compiled routines, for each call:
!   - kap_lib::get_op_mono_args (kap/public/kap_lib.f90:611-677) with
!     op_mono_min_X_to_include = 1d-10 and op_mono_factors 1 except fe56;
!   - kap_lib::op_mono_get_kap (:533-562), i.e. op_eval::eval_op_ev
!     (kap/private/op_eval.f90:257-391), with screening;
!   - kap_lib::kap_get_op_mono (:345-412);
!   - star's kap_support::frac_op_mono and kap_support::get_kap
!     (star/private/kap_support.f90:138-201, 204-524) on a bare star_info
!     with the op_mono and &kap controls of star/radiative_levitation, and
!     the standard opacity kap_lib::kap_get it would blend with.
! The work arrays are allocated once and reused for every call, as a thread's
! slice is in a run. lnfree_e = 0 and eta = -5, with zero derivatives, for
! every get_kap call (they enter only the Compton opacity).
!
! Reals are read and written as IEEE-754 bit patterns (Z16).
!
! Usage: gen_hu_kap_oracle <mono_dir> <cache_file> <calls.tsv> <inlist_kap> <out.tsv>

program gen_hu_kap_oracle

   use, intrinsic :: iso_fortran_env, only: int64, compiler_version
   use const_def, only: dp
   use const_lib, only: const_init
   use math_lib, only: math_init
   use chem_def, only: chem_isos, num_chem_isos
   use chem_lib, only: chem_init, chem_get_iso_id
   use kap_def, only: num_kap_fracs
   use kap_lib, only: kap_init, alloc_kap_handle_using_inlist, load_op_mono_data, &
      get_op_mono_params, get_op_mono_args, op_mono_get_kap, kap_get_op_mono, kap_get
   use star_def, only: star_info
   use auto_diff, only: auto_diff_real_2var_order1
   use kap_support, only: get_kap, frac_op_mono

   implicit none

   integer, parameter :: nspec = 10, max_mix = 4000, nz = 3000
   real(dp), parameter :: min_x = 1d-10
   character(len=4), parameter :: spec_names(nspec) = [character(len=4) :: &
      'h1', 'he3', 'he4', 'c12', 'n14', 'o16', 'ne20', 'mg24', 'fe56', 'ni58']

   type(star_info), pointer :: s
   type(auto_diff_real_2var_order1) :: beta
   character(len=4096) :: mono_dir, cache_file, calls_path, inlist_path, out_path, mesa_dir
   character(len=512) :: sdk_ver, arch_sha
   character(len=1024) :: line
   character(len=64) :: tag
   character(len=4096) :: buf
   integer :: ierr, ierr_std, ierr_op, ierr_kgo, uin, uout, ios, i, k, mix_id, ncall, handle
   integer :: nptot, ipe, nrad, nel, nbad, n101
   integer :: izzp(nspec)
   real(dp) :: fap(nspec), fac(nspec), factors(nspec)
   real(dp) :: xa_mix(nspec, max_mix), zbar_mix(max_mix), logT, logRho, fe
   real(dp) :: g1, gx1, gy1, kap_kgo, dlnRho_kgo, dlnT_kgo
   real(dp) :: kap_fracs(num_kap_fracs), dlnkap_dxa(nspec)
   real(dp) :: kap_std, dlnd_std, dlnT_std, kap, dlnd, dlnT
   real, pointer :: umesh(:), semesh(:), ff(:,:,:,:), rs(:,:,:)

   if (command_argument_count() /= 5) stop 'usage: gen_hu_kap_oracle mono cache calls inlist_kap out'
   call get_command_argument(1, mono_dir)
   call get_command_argument(2, cache_file)
   call get_command_argument(3, calls_path)
   call get_command_argument(4, inlist_path)
   call get_command_argument(5, out_path)
   call get_environment_variable('MESA_DIR', mesa_dir)
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('OP4STARS_ARCHIVE_SHA256', arch_sha)
   if (len_trim(arch_sha) == 0) arch_sha = 'unknown'

   call const_init(trim(mesa_dir), ierr)
   if (ierr /= 0) stop 'const_init failed'
   call math_init()
   call chem_init('isotopes.data', ierr)
   if (ierr /= 0) stop 'chem_init failed'
   call kap_init(.false., '', ierr)
   if (ierr /= 0) stop 'kap_init failed'
   handle = alloc_kap_handle_using_inlist(trim(inlist_path), ierr)
   if (ierr /= 0) stop 'alloc_kap_handle_using_inlist failed'

   call load_op_mono_data(trim(mono_dir), trim(cache_file), ierr)
   if (ierr /= 0) stop 'load_op_mono_data failed'
   call get_op_mono_params(nptot, ipe, nrad)
   allocate (umesh(nptot), semesh(nptot), ff(nptot, ipe, 4, 4), rs(nptot, 4, 4))

   ! The parts of star_info that get_kap reads.
   allocate (s)
   s% species = nspec
   s% nz = nz
   allocate (s% chem_id(nspec), s% net_iso(num_chem_isos), s% kap_frac_op_mono(nz), &
      s% op_mono_factors(nspec))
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
   s% op_mono_method = 'hu'
   s% op_mono_data_path = trim(mono_dir)
   s% op_mono_data_cache_filename = trim(cache_file)
   s% op_mono_min_X_to_include = min_x
   s% use_op_mono_alt_get_kap = .false.
   s% high_logT_op_mono_full_off = 6.3d0
   s% high_logT_op_mono_full_on = 5.8d0
   s% low_logT_op_mono_full_off = -99d0
   s% low_logT_op_mono_full_on = -99d0
   ! get_kap's own allocation branch (star/private/kap_support.f90:362-383, 411).
   nullify (s% op_mono_umesh1, s% op_mono_semesh1, s% op_mono_ff1, s% op_mono_rs1)

   open (newunit=uout, file=trim(out_path), status='replace', action='write')
   write (uout, '(A)') '# FlexMESA reference values of MESA 26.4.1''s ''hu'' OP mono opacity (#286, P3)'
   write (uout, '(A)') '# mesa_version: r26.4.1'
   write (uout, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write (uout, '(A)') '# routines: kap_lib::get_op_mono_args (kap/public/kap_lib.f90:611-677),'
   write (uout, '(A)') '#   kap_lib::op_mono_get_kap (:533-562), kap_lib::kap_get_op_mono (:345-412),'
   write (uout, '(A)') '#   kap_support::frac_op_mono, kap_lib::kap_get, kap_support::get_kap (star/private/kap_support.f90:138-524)'
   write (uout, '(A)') '# mesasdk_version: '//trim(sdk_ver)
   write (uout, '(A)') '# compiler: '//compiler_version()
   write (uout, '(A)') '# op4stars: OP4STARS_1.3.tar.xz, sha256 '//trim(arch_sha)
   write (uout, '(A)') '# controls: op_mono_method = ''hu'', high_logT_op_mono_full_off = 6.3, high_logT_op_mono_full_on = 5.8,'
   write (uout, '(A)') '#   low = -99, op_mono_min_X_to_include = 1d-10, screening = .true.; &kap from inlist_kap'
   write (uout, '(A)') '# rows: call <n> <k> <nel> <izzp,...> <fap,...> <fac,...> <ierr_op> <g1> <gx1> <gy1>'
   write (uout, '(A)') '#   <ierr_kgo> <kap> <dlnkap_dlnRho> <dlnkap_dlnT> <beta val> <beta d1val1> <beta d1val2>'
   write (uout, '(A)') '#   <ierr_std> <kap_std> <dlnd_std> <dlnT_std> <ierr> <kap> <dlnkap_dlnd> <dlnkap_dlnT>'
   write (uout, '(A)') '# outputs a routine leaves unset after a nonzero ierr hold the zeros the driver stored before the call'

   open (newunit=uin, file=trim(calls_path), status='old', action='read')
   ncall = 0
   nbad = 0
   n101 = 0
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
      case ('call')
         k = int_field(line, 2)
         logT = hex_real(field(line, 3))
         logRho = hex_real(field(line, 4))
         mix_id = int_field(line, 5)
         fe = hex_real(field(line, 6))
         ncall = ncall + 1
         factors = 1d0
         factors(9) = fe
         s% op_mono_factors = factors

         izzp = 0
         fap = 0
         fac = 0
         call get_op_mono_args(nspec, xa_mix(:, mix_id), min_x, s% chem_id, factors, &
            nel, izzp, fap, fac, ierr)
         if (ierr /= 0) stop 'get_op_mono_args failed'

         g1 = 0; gx1 = 0; gy1 = 0
         ierr_op = 0
         call op_mono_get_kap(nel, izzp(1:nel), fap, fac, logT, logRho, .true., &
            g1, gx1, gy1, umesh, semesh, ff, rs, ierr_op)
         if (ierr_op == 101) n101 = n101 + 1

         kap_kgo = 0; dlnRho_kgo = 0; dlnT_kgo = 0
         ierr_kgo = 0
         call kap_get_op_mono(handle, zbar_mix(mix_id), logRho, logT, .false., &
            nel, izzp(1:nel), fap, fac, .true., umesh, semesh, ff, rs, &
            kap_kgo, dlnRho_kgo, dlnT_kgo, ierr_kgo)

         beta = frac_op_mono(s, logRho, logT)
         ierr_std = 0
         kap_std = 0; dlnd_std = 0; dlnT_std = 0
         call kap_get(handle, nspec, s% chem_id, s% net_iso, xa_mix(:, mix_id), &
            logRho, logT, 0d0, 0d0, 0d0, -5d0, 0d0, 0d0, &
            kap_fracs, kap_std, dlnd_std, dlnT_std, dlnkap_dxa, ierr_std)
         ierr = 0
         kap = 0; dlnd = 0; dlnT = 0
         call get_kap(s, k, zbar_mix(mix_id), xa_mix(:, mix_id), logRho, logT, &
            0d0, 0d0, 0d0, -5d0, 0d0, 0d0, &
            kap_fracs, kap, dlnd, dlnT, ierr)
         if (ierr /= 0) nbad = nbad + 1

         write (buf, '(a,i0,a,i0,a,i0)') 'call'//char(9), ncall, char(9), k, char(9), nel
         call append_list_int(buf, izzp(1:nel))
         call append_list_real(buf, fap(1:nel))
         call append_list_real(buf, fac(1:nel))
         write (uout, '(a,a,i0,3(a,z16.16),a,i0,3(a,z16.16),3(a,z16.16),a,i0,3(a,z16.16),a,i0,3(a,z16.16))') &
            trim(buf), char(9), ierr_op, char(9), g1, char(9), gx1, char(9), gy1, &
            char(9), ierr_kgo, char(9), kap_kgo, char(9), dlnRho_kgo, char(9), dlnT_kgo, &
            char(9), beta% val, char(9), beta% d1val1, char(9), beta% d1val2, &
            char(9), ierr_std, char(9), kap_std, char(9), dlnd_std, char(9), dlnT_std, &
            char(9), ierr, char(9), kap, char(9), dlnd, char(9), dlnT
      case default
         stop 'unknown line in calls file'
      end select
   end do
   close (uin)
   close (uout)
   write (*, '(a,i0,a,i0,a,i0)') 'calls ', ncall, ', op_mono_get_kap ierr = 101: ', n101, &
      ', get_kap ierr /= 0: ', nbad

contains

   subroutine append_list_int(buf, v)
      character(len=*), intent(inout) :: buf
      integer, intent(in) :: v(:)
      character(len=32) :: t
      integer :: j
      buf = trim(buf)//char(9)
      do j = 1, size(v)
         write (t, '(i0)') v(j)
         if (j > 1) buf = trim(buf)//','
         buf = trim(buf)//trim(t)
      end do
   end subroutine append_list_int

   subroutine append_list_real(buf, v)
      character(len=*), intent(inout) :: buf
      real(dp), intent(in) :: v(:)
      character(len=32) :: t
      integer :: j
      buf = trim(buf)//char(9)
      do j = 1, size(v)
         write (t, '(z16.16)') v(j)
         if (j > 1) buf = trim(buf)//','
         buf = trim(buf)//trim(t)
      end do
   end subroutine append_list_real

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

end program gen_hu_kap_oracle
