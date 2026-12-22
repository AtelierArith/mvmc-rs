program zero_columns
  implicit none
  real(8), parameter :: large = 2d0**1000, small = 2d0**(-1030), answer = 2d0**(-30)
  real(8) :: a(4,4), work(1024), pf, rwork(4)
  real(8), parameter :: h = 1.5d0 * 2d0**1023
  real(8) :: pairs(10,10)
  integer :: p(10)
  complex(8) :: z(4,4), zwork(1024), zpf, expected
  integer :: ipiv(4), info, lane

  ! The reciprocal of the last paired pivot overflows. The two update
  ! vectors are zero, so the first pair is unchanged in DSKR2 and ZSKR2.
  a=0d0
  a(1,2)=large
  a(3,4)=small
  a=a-transpose(a)
  call dskpfa('U','P',4,a,4,pf,ipiv,work,size(work),info)
  print '(A,I2,A,ES26.16)', 'DSKPFA INFO=', info, ' Pf=', pf
  if (info /= 0 .or. any(ipiv /= [1,2,3,4])) error stop 'unexpected real pivot'
  if (.not. (abs(pf-answer) <= 4*epsilon(1d0)*answer)) error stop 'real Pfaffian'

  ! A(1,7) overflows on the first update. With a finite next reciprocal,
  ! DSKR2 must still skip columns in which both coefficients vanish.
  pairs=0d0
  pairs(1,2)=2d0
  pairs(3,4)=1d0
  pairs(5,6)=1d0
  pairs(7,8)=1d0
  pairs(9,10)=4d0
  pairs(1,10)=2d0
  pairs(7,9)=h
  pairs(1,7)=h
  pairs=pairs-transpose(pairs)
  call dskpfa('U','P',10,pairs,10,pf,p,work,size(work),info)
  print '(A,I2,A,ES26.16)', 'DSKPFA(10) INFO=', info, ' Pf=', pf
  if (info /= 0 .or. .not. (abs(pf-8d0) <= 4*epsilon(1d0)*8d0)) error stop 'finite reciprocal'

  do lane=0,1
    z=(0d0,0d0)
    z(1,2)=large
    z(3,4)=cmplx(small,lane*small,kind=8)
    z=z-transpose(z)
    expected=cmplx(answer,lane*answer,kind=8)
    call zskpfa('U','P',4,z,4,zpf,ipiv,zwork,size(zwork),rwork,info)
    print '(A,I2,A,2ES26.16)', 'ZSKPFA INFO=', info, ' Pf=', zpf
    if (info /= 0 .or. any(ipiv /= [1,2,3,4])) error stop 'unexpected complex pivot'
    if (.not. (abs(zpf-expected) <= 4*epsilon(1d0)*abs(expected))) error stop 'complex Pfaffian'
  enddo
end program zero_columns
