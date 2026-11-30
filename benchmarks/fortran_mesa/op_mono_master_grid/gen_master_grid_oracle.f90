! SPDX-License-Identifier: GPL-3.0-or-later
!
! Reference values of MESA 26.4.1's Mombarg master-grid loader (#286, P1a).
!
! Loads OP_mono_master_grid_MESA_emesh.txt through MESA's own
! `op_load_master::load_op_master` (kap/private/op_load_master.f90:33-78), the
! routine `kap_lib::call_load_op_master` (kap/public/kap_lib.f90:432-440)
! calls, and writes, as IEEE-754 bit patterns:
!   - iz(1:17), ite(1:1648), jne(1:1648) and amamu(1:17) in full;
!   - epatom, sig and eumesh at the (ke, n, m) points listed in the points file;
!   - digests of epatom, sig and eumesh over every element, in Fortran memory
!     order (column-major (ke, n, m)), whole-array and per element ke.
! It also reads a file of synthetic fields with the loader's edit descriptors
! (F14.10, E12.6E3, E13.6E3, I2, I3) on a unit opened as the loader opens its
! file, so the FlexMESA parser can be checked on forms the grid does not hold.
!
! Digest (identical in the Rust test): for each 64-bit pattern x, in order,
!   poly = mod(poly*65599 + limb, 2147483647) for limb = bits 0-15, 16-31,
!          32-47 and 48-63 of x, in that order (poly starts at 0);
!   sum_lo = sum of bits 0-31 of x, sum_hi = sum of bits 32-63 of x (exact in
!          int64 for up to 2**31 values).
! Every intermediate stays below 2**63, so no integer overflow occurs.
!
! Usage: gen_master_grid_oracle <master_grid.txt> <points.tsv>
!                               <synthetic_fields.txt> <out.tsv>

program gen_master_grid_oracle

   use, intrinsic :: iso_fortran_env, only: int64, compiler_version
   use const_def, only: dp
   use op_load_master, only: load_op_master

   implicit none

   integer, parameter :: nel = 17, np = 1648, nptot = 10000
   integer(int64), parameter :: poly_base = 65599_int64
   integer(int64), parameter :: poly_mod = 2147483647_int64

   character(len=4096) :: grid_path, points_path, synth_path, out_path
   character(len=512) :: sdk_ver, grid_sha
   character(len=256) :: synth_line
   integer, pointer :: iz(:), ite(:), jne(:)
   real(dp), pointer :: sig(:, :, :), epatom(:, :), amamu(:), eumesh(:, :, :)
   integer :: ierr, u, up, ke, n, m, ios, i
   integer(int64) :: t0, t1, rate
   integer(int64) :: d_all(3, 3), d_el(3, nel, 3)

   if (command_argument_count() /= 4) stop 'usage: gen_master_grid_oracle grid points synth out'
   call get_command_argument(1, grid_path)
   call get_command_argument(2, points_path)
   call get_command_argument(3, synth_path)
   call get_command_argument(4, out_path)
   call get_environment_variable('MESASDK_VERSION_STR', sdk_ver)
   if (len_trim(sdk_ver) == 0) sdk_ver = 'unknown'
   call get_environment_variable('MASTER_GRID_SHA256', grid_sha)
   if (len_trim(grid_sha) == 0) grid_sha = 'unknown'

   ierr = 0
   call system_clock(t0, rate)
   call load_op_master(trim(grid_path), iz, ite, jne, epatom, amamu, sig, eumesh, ierr)
   call system_clock(t1)
   if (ierr /= 0) stop 'load_op_master failed'
   write (*, '(a,f10.3,a)') 'load_op_master wall time: ', real(t1 - t0, dp)/real(rate, dp), ' s'

   open (newunit=u, file=trim(out_path), status='replace', action='write')
   write (u, '(A)') '# FlexMESA reference values of MESA 26.4.1 load_op_master (#286, P1a)'
   write (u, '(A)') '# mesa_version: r26.4.1'
   write (u, '(A)') '# mesa_git_commit: c8c202662922a22b3efefa824473ad615c623afd'
   write (u, '(A)') '# routine: op_load_master::load_op_master (kap/private/op_load_master.f90:33-78)'
   write (u, '(A)') '# mesasdk_version: '//trim(sdk_ver)
   write (u, '(A)') '# compiler: '//compiler_version()
   write (u, '(A)') '# source_file: OP_mono_master_grid_MESA_emesh.txt (7565468656 bytes)'
   write (u, '(A)') '# source_sha256: '//trim(grid_sha)
   write (u, '(A)') '# digest: poly = (poly*65599 + 16-bit limb) mod 2147483647 over limbs low to high;'
   write (u, '(A)') '#         sum_lo/sum_hi = exact sums of the low/high 32 bits; Fortran order (ke,n,m)'
   write (u, '(A)') 'kind	a	b	c	value'

   do ke = 1, nel
      write (u, '(a,i0,a,i0)') 'iz	', ke, '	0	0	', iz(ke)
   end do
   do n = 1, np
      write (u, '(a,i0,a,i0)') 'ite	', n, '	0	0	', ite(n)
      write (u, '(a,i0,a,i0)') 'jne	', n, '	0	0	', jne(n)
   end do
   do ke = 1, nel
      write (u, '(a,i0,a,z16.16)') 'amamu	', ke, '	0	0	', amamu(ke)
   end do

   ! Points: lines "ke n m"; '#' lines are comments.
   open (newunit=up, file=trim(points_path), status='old', action='read')
   do
      read (up, '(a)', iostat=ios) synth_line
      if (ios /= 0) exit
      if (synth_line(1:1) == '#' .or. len_trim(synth_line) == 0) cycle
      read (synth_line, *) ke, n, m
      write (u, '(a,i0,a,i0,a,z16.16)') 'epatom	', ke, '	', n, '	0	', epatom(ke, n)
      write (u, '(a,i0,a,i0,a,i0,a,z16.16)') 'sig	', ke, '	', n, '	', m, '	', sig(ke, n, m)
      write (u, '(a,i0,a,i0,a,i0,a,z16.16)') 'eumesh	', ke, '	', n, '	', m, '	', eumesh(ke, n, m)
   end do
   close (up)

   ! Digests. Index 1 = epatom, 2 = sig, 3 = eumesh.
   d_all = 0
   d_el = 0
   do n = 1, np
      do ke = 1, nel
         call digest_update(d_all(:, 1), d_el(:, ke, 1), epatom(ke, n))
      end do
   end do
   do m = 1, nptot
      do n = 1, np
         do ke = 1, nel
            call digest_update(d_all(:, 2), d_el(:, ke, 2), sig(ke, n, m))
            call digest_update(d_all(:, 3), d_el(:, ke, 3), eumesh(ke, n, m))
         end do
      end do
   end do
   call write_digest(u, 'epatom', 1)
   call write_digest(u, 'sig', 2)
   call write_digest(u, 'eumesh', 3)

   call read_synthetic(u)
   close (u)

contains

   subroutine digest_update(d, de, x)
      integer(int64), intent(inout) :: d(3), de(3)
      real(dp), intent(in) :: x
      integer(int64) :: bits
      integer :: j
      bits = transfer(x, 0_int64)
      do j = 0, 3
         d(1) = mod(d(1)*poly_base + ibits(bits, 16*j, 16), poly_mod)
         de(1) = mod(de(1)*poly_base + ibits(bits, 16*j, 16), poly_mod)
      end do
      d(2) = d(2) + ibits(bits, 0, 32)
      d(3) = d(3) + ibits(bits, 32, 32)
      de(2) = de(2) + ibits(bits, 0, 32)
      de(3) = de(3) + ibits(bits, 32, 32)
   end subroutine digest_update

   subroutine write_digest(u, name, k)
      integer, intent(in) :: u, k
      character(len=*), intent(in) :: name
      integer :: e
      write (u, '(a,a,a,i0,a,i0,a,i0)') 'digest_', name, '	0	', d_all(2, k), '	', d_all(3, k), '	', d_all(1, k)
      do e = 1, nel
         write (u, '(a,a,a,i0,a,i0,a,i0,a,i0)') 'digest_', name, '	', e, '	', d_el(2, e, k), '	', &
            d_el(3, e, k), '	', d_el(1, e, k)
      end do
   end subroutine write_digest

   ! Each line of the synthetic file is a 3-character descriptor code (E12,
   ! E13, F14, I02, I03) followed by one field. The field is written alone to
   ! a temporary file, which is then opened with load_op_master's specifiers
   ! (form='formatted', action='read') and read with the descriptor, so that a
   ! failed read cannot leave the synthetic file mispositioned.
   subroutine read_synthetic(u)
      integer, intent(in) :: u
      integer :: us, uf, line, ios, iv, w
      character(len=256) :: rec
      character(len=3) :: code
      character(len=4200) :: tmp_path
      real(dp) :: x
      tmp_path = trim(out_path)//'.field'
      open (newunit=us, file=trim(synth_path), form='formatted', action='read', status='old')
      line = 0
      do
         read (us, '(a)', iostat=ios) rec
         if (is_iostat_end(ios)) exit
         if (ios /= 0) stop 'synthetic: unreadable line'
         line = line + 1
         code = rec(1:3)
         open (newunit=uf, file=trim(tmp_path), status='replace', action='write')
         select case (code)
         case ('E12')
            w = 12
         case ('E13')
            w = 13
         case ('F14')
            w = 14
         case ('I02')
            w = 2
         case ('I03')
            w = 3
         case default
            stop 'synthetic: unknown code'
         end select
         ! Exactly w characters, trailing blanks included.
         write (uf, '(a)') rec(4:3 + w)
         close (uf)
         open (newunit=uf, file=trim(tmp_path), form='formatted', action='read', status='old')
         select case (code)
         case ('E12')
            read (uf, '(E12.6E3)', iostat=ios) x
         case ('E13')
            read (uf, '(E13.6E3)', iostat=ios) x
         case ('F14')
            read (uf, '(F14.10)', iostat=ios) x
         case ('I02')
            read (uf, '(i2)', iostat=ios) iv
         case ('I03')
            read (uf, '(i3)', iostat=ios) iv
         case default
            stop 'synthetic: unknown code'
         end select
         close (uf, status='delete')
         if (ios /= 0) then
            write (u, '(a,a,a,i0,a,i0)') 'synth_err	', code, '	', line, '	0	', ios
         else if (code(1:1) == 'I') then
            write (u, '(a,a,a,i0,a,i0)') 'synth_int	', code, '	', line, '	0	', iv
         else
            write (u, '(a,a,a,i0,a,z16.16)') 'synth_real	', code, '	', line, '	0	', x
         end if
      end do
      close (us)
   end subroutine read_synthetic

end program gen_master_grid_oracle
