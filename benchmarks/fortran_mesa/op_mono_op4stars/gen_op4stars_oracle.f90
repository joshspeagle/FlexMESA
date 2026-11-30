! SPDX-License-Identifier: GPL-3.0-or-later
!
! Reference values of MESA 26.4.1's OP4STARS loader (#286, P1b).
!
! Loads the OP4STARS 1.3 `mono` directory through MESA's own
! `op_load::op_dload` (kap/private/op_load.f:33-394), the routine
! `kap_lib::load_op_mono_data` (kap/public/kap_lib.f90:420-430) calls, and
! writes, as IEEE-754 bit patterns (reals, `z8.8`) or decimal (integers):
!   - the scalars of module op_def and of the common blocks /mesh/ and
!     /cimesh/, and what `op_load::msh` returns;
!   - jn1, jn2, int, U (/cimesh/) and uf (msh) in full;
!   - the other arrays at the points listed in the points file;
!   - digests of every array in Fortran memory order (column-major), whole,
!     and for yy2 also per block of 10,000,000 values.
! It also reads a file of synthetic values list-directed (READ(u,*)), as
! op_dload reads the .index files, so the FlexMESA reader can be checked on
! forms the data do not hold.
!
! Digest (identical in the Rust test): for each 32-bit pattern x (a REAL's
! bits or an INTEGER), in order,
!   poly = mod(poly*65599 + limb, 2147483647) for limb = bits 0-15, then
!          bits 16-31 of x (poly starts at 0);
!   sum_lo = sum of bits 0-15 of x, sum_hi = sum of bits 16-31 of x.
! Every intermediate stays below 2**63, so no integer overflow occurs.
!
! The cache argument is the op_mono_data_cache_filename handed to op_dload.
! op_dload reads it if it exists and otherwise tries to write it after the
! text load; a path inside a directory that does not exist makes it do
! neither.
!
! Usage: gen_op4stars_oracle <mono_dir> <cache_file> <points.tsv>
!                            <synthetic_list.txt> <out.tsv>

program gen_op4stars_oracle

   use, intrinsic :: iso_fortran_env, only: int32, int64, compiler_version
   use math_lib, only: math_init
   use op_def, only: nptot, ite1, ite2, ite3, jne3, ntotp, nc, nf, jn1, jn2, &
                     int_op => int, umin, umax, epatom, oplnck, ne1p, ne2p, np, kp1, &
                     kp2, kp3, npp, fionp, yy2, nx, yx
   use op_load, only: op_dload, msh, have_loaded_op

   implicit none

   integer(int64), parameter :: poly_base = 65599_int64
   integer(int64), parameter :: poly_mod = 2147483647_int64
   integer, parameter :: yy2_block = 10000000

   ! common /mesh/ (op_load.f:49) and /cimesh/ (op_load.f:400).
   integer :: ntotv_c
   real :: dv_c, dv1_c, umesh_c(nptot), semesh_c(nptot)
   common /mesh/ ntotv_c, dv_c, dv1_c, umesh_c, semesh_c
   real :: cu(100), aa(nptot), bb(nptot)
   integer :: cin(nptot), itot, cnn
   common /cimesh/ cu, aa, bb, cin, itot, cnn

   character(len=4096) :: mono_dir, cache_path, points_path, synth_path, out_path
   character(len=512) :: sdk_ver, archive_sha
   character(len=256) :: line
   character(len=8) :: kind
   integer :: ierr, u, up, i, i1, i2, i3, i4, ios, k
   integer(int64) :: t0, t1, rate
   integer(int64) :: dg(3)
   integer :: ntot_m
   real :: dv_m, dscat_m, uf_m(0:100), umesh_m(nptot), semesh_m(nptot)

   if (command_argument_count() /= 5) stop 'usage: gen_op4stars_oracle mono cache points synth out'
   call get_command_argument(1, mono_dir)
   call get_command_argument(2, cache_path)
   call get_command_argument(3, points_path)
   call get_command_argument(4, synth_path)
   call get_command_argument(5, out_path)
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('OP4STARS_ARCHIVE_SHA256', archive_sha)
   if (len_trim(archive_sha) == 0) archive_sha = 'unknown'

   call math_init()
   ierr = 0
   call system_clock(t0, rate)
   call op_dload(trim(mono_dir), trim(cache_path), ierr)
   call system_clock(t1)
   if (ierr /= 0) then
      write (*, *) 'op_dload ierr = ', ierr
      stop 'op_dload failed'
   end if
   write (*, '(a,f10.3,a)') 'op_dload wall time: ', real(t1 - t0)/real(rate), ' s'
   ! A second call naming another directory returns at once (op_load.f:82).
   call op_dload('/nonexistent-op-mono-dir', '', ierr)
   if (ierr /= 0 .or. .not. have_loaded_op) stop 'second op_dload call failed'

   call msh(dv_m, ntot_m, umesh_m, semesh_m, uf_m, dscat_m)

   open (newunit=u, file=trim(out_path), status='replace', action='write')
   write (u, '(A)') '# FlexMESA reference values of MESA 26.4.1 op_dload (#286, P1b)'
   write (u, '(A)') '# mesa_version: r26.4.1'
   write (u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write (u, '(A)') '# routine: op_load::op_dload (kap/private/op_load.f:33-394), op_load::msh (:446-472)'
   write (u, '(A)') '# mesasdk_version: '//trim(sdk_ver)
   write (u, '(A)') '# compiler: '//compiler_version()
   write (u, '(A)') '# source: OP4STARS_1.3/mono of OP4STARS_1.3.tar.xz (Zenodo 4390522)'
   write (u, '(A)') '# source_archive_sha256: '//trim(archive_sha)
   write (u, '(A)') '# digest: poly = (poly*65599 + 16-bit limb) mod 2147483647 over the two limbs'
   write (u, '(A)') '#         of each 32-bit pattern, low first; sum_lo/sum_hi = sums of the limbs;'
   write (u, '(A)') '#         Fortran memory order. Value rows: reals as z8.8, integers in decimal.'
   write (u, '(A)') 'kind	i1	i2	i3	i4	value'

   ! Scalars.
   call wi('ntotv', ntotv_c)
   call wr('dv', dv_c)
   call wr('dv1', dv1_c)
   call wi('itot', itot)
   call wi('cimesh_nn', cnn)
   call wi('ite1', ite1)
   call wi('ite2', ite2)
   call wi('ite3', ite3)
   call wi('jne3', jne3)
   call wi('ntotp', ntotp)
   call wi('nc', nc)
   call wi('nf', nf)
   call wr('umin', umin)
   call wr('umax', umax)
   call wi('msh_ntot', ntot_m)
   call wr('msh_dv', dv_m)
   call wr('msh_dscat', dscat_m)

   ! Small arrays in full.
   do i = 1, 91
      write (u, '(a,i0,a,i0)') 'jn1	', i, '	0	0	0	', jn1(i)
      write (u, '(a,i0,a,i0)') 'jn2	', i, '	0	0	0	', jn2(i)
   end do
   do i = 1, 17
      write (u, '(a,i0,a,i0)') 'int	', i, '	0	0	0	', int_op(i)
   end do
   do i = 1, 100
      write (u, '(a,i0,a,z8.8)') 'cimesh_u	', i, '	0	0	0	', cu(i)
   end do
   do i = 0, 100
      write (u, '(a,i0,a,z8.8)') 'msh_uf	', i, '	0	0	0	', uf_m(i)
   end do

   ! Points.
   open (newunit=up, file=trim(points_path), status='old', action='read')
   do
      read (up, '(a)', iostat=ios) line
      if (ios /= 0) exit
      if (line(1:1) == '#' .or. len_trim(line) == 0) cycle
      read (line, *) kind, i1, i2, i3, i4
      select case (trim(kind))
      case ('e3')
         call pr('epatom', epatom(i1, i2, i3))
         call pr('oplnck', oplnck(i1, i2, i3))
         call pi('ne1p', ne1p(i1, i2, i3))
         call pi('ne2p', ne2p(i1, i2, i3))
         call pi('np', np(i1, i2, i3))
         call pi('kp1', kp1(i1, i2, i3))
         call pi('kp2', kp2(i1, i2, i3))
         call pi('kp3', kp3(i1, i2, i3))
         call pi('npp', npp(i1, i2, i3))
      case ('fion')
         call pr('fionp', fionp(i1, i2, i3, i4))
      case ('yy2')
         call pr('yy2', yy2(i1))
      case ('nxyx')
         call pi('nx', nx(i1))
         call pr('yx', yx(i1))
      case ('mesh')
         call pr('umesh', umesh_c(i1))
         call pr('semesh', semesh_c(i1))
         call pr('cimesh_aa', aa(i1))
         call pr('cimesh_bb', bb(i1))
         call pi('cimesh_in', cin(i1))
         call pr('msh_umesh', umesh_m(i1))
         call pr('msh_semesh', semesh_m(i1))
      case default
         stop 'points: unknown kind'
      end select
   end do
   close (up)

   ! Digests, whole arrays in memory order.
   call dr('umesh', umesh_c)
   call dr('semesh', semesh_c)
   call dr('cimesh_u', cu)
   call dr('cimesh_aa', aa)
   call dr('cimesh_bb', bb)
   call di('cimesh_in', cin)
   call di('jn1', jn1)
   call di('jn2', jn2)
   call di('int', int_op)
   call dr('epatom', reshape(epatom, [size(epatom)]))
   call dr('oplnck', reshape(oplnck, [size(oplnck)]))
   call di('ne1p', reshape(ne1p, [size(ne1p)]))
   call di('ne2p', reshape(ne2p, [size(ne2p)]))
   call dr('fionp', reshape(fionp, [size(fionp)]))
   call di('np', reshape(np, [size(np)]))
   call di('kp1', reshape(kp1, [size(kp1)]))
   call di('kp2', reshape(kp2, [size(kp2)]))
   call di('kp3', reshape(kp3, [size(kp3)]))
   call di('npp', reshape(npp, [size(npp)]))
   call dr('yy2', yy2)
   do k = 1, size(yy2)/yy2_block
      dg = 0
      do i = (k - 1)*yy2_block + 1, k*yy2_block
         call upd(dg, transfer(yy2(i), 0_int32))
      end do
      write (u, '(a,i0,a,i0,a,i0,a,i0)') 'digest_yy2_block	', k, '	', dg(2), '	', dg(3), '	', dg(1)
   end do
   call di('nx', nx)
   call dr('yx', yx)
   call dr('msh_uf', uf_m)

   call read_synthetic()
   close (u)

contains

   subroutine wi(name, v)
      character(len=*), intent(in) :: name
      integer, intent(in) :: v
      write (u, '(a,a,i0)') name, '	0	0	0	0	', v
   end subroutine wi

   subroutine wr(name, v)
      character(len=*), intent(in) :: name
      real, intent(in) :: v
      write (u, '(a,a,z8.8)') name, '	0	0	0	0	', v
   end subroutine wr

   subroutine pi(name, v)
      character(len=*), intent(in) :: name
      integer, intent(in) :: v
      write (u, '(a,a,i0,a,i0,a,i0,a,i0,a,i0)') name, '	', i1, '	', i2, '	', i3, '	', i4, '	', v
   end subroutine pi

   subroutine pr(name, v)
      character(len=*), intent(in) :: name
      real, intent(in) :: v
      write (u, '(a,a,i0,a,i0,a,i0,a,i0,a,z8.8)') name, '	', i1, '	', i2, '	', i3, '	', i4, '	', v
   end subroutine pr

   subroutine upd(d, bits)
      integer(int64), intent(inout) :: d(3)
      integer(int32), intent(in) :: bits
      integer(int64) :: lo, hi
      lo = int(ibits(bits, 0, 16), int64)
      hi = int(ibits(bits, 16, 16), int64)
      d(1) = mod(d(1)*poly_base + lo, poly_mod)
      d(1) = mod(d(1)*poly_base + hi, poly_mod)
      d(2) = d(2) + lo
      d(3) = d(3) + hi
   end subroutine upd

   subroutine dr(name, a)
      character(len=*), intent(in) :: name
      real, intent(in) :: a(:)
      integer(int64) :: d(3)
      integer :: j
      d = 0
      do j = 1, size(a)
         call upd(d, transfer(a(j), 0_int32))
      end do
      write (u, '(a,a,a,i0,a,i0,a,i0)') 'digest_', name, '	0	', d(2), '	', d(3), '	', d(1)
   end subroutine dr

   subroutine di(name, a)
      character(len=*), intent(in) :: name
      integer, intent(in) :: a(:)
      integer(int64) :: d(3)
      integer :: j
      d = 0
      do j = 1, size(a)
         call upd(d, a(j))
      end do
      write (u, '(a,a,a,i0,a,i0,a,i0)') 'digest_', name, '	0	', d(2), '	', d(3), '	', d(1)
   end subroutine di

   ! Each line of the synthetic file is a code (R: one default REAL, I: one
   ! default INTEGER), a blank, and the text, read list-directed from an
   ! internal file as op_dload reads its .index records (op_load.f:142-146).
   subroutine read_synthetic()
      integer :: us, n, ios2, iv
      real :: x
      character(len=256) :: rec
      open (newunit=us, file=trim(synth_path), form='formatted', action='read', status='old')
      n = 0
      do
         read (us, '(a)', iostat=ios2) rec
         if (is_iostat_end(ios2)) exit
         if (ios2 /= 0) stop 'synthetic: unreadable line'
         n = n + 1
         if (rec(1:1) == 'R') then
            read (rec(3:), *, iostat=ios2) x
            if (ios2 /= 0) then
               write (u, '(a,i0,a,i0)') 'synth_err	', n, '	0	0	0	', ios2
            else
               write (u, '(a,i0,a,z8.8)') 'synth_real	', n, '	0	0	0	', x
            end if
         else if (rec(1:1) == 'I') then
            read (rec(3:), *, iostat=ios2) iv
            if (ios2 /= 0) then
               write (u, '(a,i0,a,i0)') 'synth_err	', n, '	0	0	0	', ios2
            else
               write (u, '(a,i0,a,i0)') 'synth_int	', n, '	0	0	0	', iv
            end if
         else
            stop 'synthetic: unknown code'
         end if
      end do
      close (us)
   end subroutine read_synthetic

end program gen_op4stars_oracle
