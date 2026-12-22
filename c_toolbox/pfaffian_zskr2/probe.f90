program cancellation
  implicit none
  complex(8) :: original(4,4), a(4,4), work(1024), z, pf
  real(8) :: rwork(4)
  integer :: col, row, ipiv(4), info, lane
  do lane=0,1
    z = cmplx(2d0**(-52), lane*2d0**(-53), kind=8)
    original=(0d0,0d0)
    original(1,2)=1d0
    original(1,3)=1d0
    original(1,4)=-2d0
    original(2,3)=2d0
    original(2,4)=z
    original(3,4)=4d0
    do col=1,4
      do row=col+1,4
        original(row,col)=-original(col,row)
      enddo
    enddo
    a=original
    call zsktf2('U','N',4,a,4,ipiv,info)
    if (info /= 0 .or. any(ipiv /= [1,2,3,4])) error stop 'unexpected pivot'
    pf=a(1,2)*a(3,4)
    call check('ZSKTF2', z, pf, info)
    a=original
    call zsktrf('U','N',4,a,4,ipiv,work,size(work),info)
    if (info /= 0 .or. any(ipiv /= [1,2,3,4])) error stop 'unexpected pivot'
    pf=a(1,2)*a(3,4)
    call check('ZSKTRF', z, pf, info)
    a=original
    call zskpfa('U','P',4,a,4,pf,ipiv,work,size(work),rwork,info)
    call check('ZSKPFA', z, pf, info)
  enddo
contains
  subroutine check(routine, z, pf, info)
    character(*), intent(in) :: routine
    complex(8), intent(in) :: z, pf
    integer, intent(in) :: info
    print '(A,A,I2,A,2ES26.16)', routine, ' INFO=', info, ' Pf=', pf
    if (info /= 0) error stop 'factorization failed'
    ! Power-of-two entries keep all three operations in range.
    if (.not. (abs(pf+z) <= 4*epsilon(1d0)*abs(z))) error stop 'lost Pfaffian lane'
  end subroutine
end program cancellation
