! Replay one recorded DGEEV call (#807) through the MESA SDK LAPACK.
!
! Usage: replay_dgeev <call_NNNN.txt> <out.txt>
!
! Reads the scalar arguments and the nonzero entries of A recorded by
! dgeev_tap_wrap.c, calls DGEEV with the same JOBVL, JOBVR, N, LDA, LDVL,
! LDVR and LWORK, and writes INFO, WORK(1), WR, WI, the XOR of every VR
! column, and every VR column in full. Reals are written as IEEE-754 binary64
! bit patterns (Z16.16). Linked as libstar is linked into MESA
! ($(LOAD_CRMATH) $(LOAD_LAPACK) $(LOAD_BLAS) from utils/makefile_header).
program replay_dgeev
   implicit none
   integer, parameter :: dp = kind(1.0d0)
   character(len=4096) :: in_path, out_path, line
   character(len=16) :: key
   character(len=1) :: jobvl, jobvr
   integer :: n, lda, ldvl, ldvr, lwork, info, i, j, ios, u_in, u_out
   integer(8) :: hexbits, x
   real(dp), allocatable :: a(:,:), wr(:), wi(:), vl(:,:), vr(:,:), work(:)

   call get_command_argument(1, in_path)
   call get_command_argument(2, out_path)
   open(newunit=u_in, file=trim(in_path), status='old', action='read')
   n = -1; lda = -1; ldvl = -1; ldvr = -1; lwork = -1
   jobvl = ' '; jobvr = ' '
   do
      read(u_in, '(a)', iostat=ios) line
      if (ios /= 0) exit
      read(line, *) key
      select case (trim(key))
      case ('jobvl'); read(line, *) key, jobvl
      case ('jobvr'); read(line, *) key, jobvr
      case ('n'); read(line, *) key, n
      case ('lda'); read(line, *) key, lda
      case ('ldvl'); read(line, *) key, ldvl
      case ('ldvr'); read(line, *) key, ldvr
      case ('lwork')
         read(line, *) key, lwork
         allocate(a(lda, n), wr(n), wi(n), vl(max(ldvl, 1), n), &
                  vr(max(ldvr, 1), n), work(max(lwork, 1)))
         a = 0.0_dp
      case ('A')
         read(line(2:), *) i, j
         read(line(index(trim(line), ' ', back=.true.) + 1:), '(z16)') hexbits
         a(i, j) = transfer(hexbits, 1.0_dp)
      case ('info')
         exit
      end select
   end do
   close(u_in)

   call dgeev(jobvl, jobvr, n, a, lda, wr, wi, vl, max(ldvl, 1), vr, &
              max(ldvr, 1), work, lwork, info)

   open(newunit=u_out, file=trim(out_path), status='replace', action='write')
   write(u_out, '(a,1x,i0)') 'info', info
   write(u_out, '(a,1x,z16.16)') 'work1', work(1)
   do i = 1, n
      write(u_out, '(a,1x,i0,1x,z16.16)') 'WR', i, wr(i)
   end do
   do i = 1, n
      write(u_out, '(a,1x,i0,1x,z16.16)') 'WI', i, wi(i)
   end do
   if (jobvr == 'V' .or. jobvr == 'v') then
      do j = 1, n
         x = 0
         do i = 1, n
            x = ieor(x, transfer(vr(i, j), x))
         end do
         write(u_out, '(a,1x,i0,1x,z16.16)') 'VRX', j, x
      end do
      do j = 1, n
         do i = 1, n
            write(u_out, '(a,1x,i0,1x,i0,1x,z16.16)') 'VRFULL', i, j, vr(i, j)
         end do
      end do
   end if
   close(u_out)
end program replay_dgeev
