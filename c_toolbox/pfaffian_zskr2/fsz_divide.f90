program fsz_divide
  implicit none
  complex(8) :: a(4,4), p, pf
  real(8) :: delta, scale
  integer :: col, row, ipiv(4), info, sample
  do sample=1,7
    delta = merge(0d0, 2d0**(-24), sample > 1 .and. mod(sample,2) == 1)
    scale = merge(2d0, 1d0, sample > 3)
    if (sample == 1) then
      p = (5.51254394295217143d0, 1.90869194294736211d0)
    else
      p = (5d0, 19d0)
    endif
    a = (0d0,0d0)
    a(1,2) = delta - scale
    a(1,4) = 1d0
    a(2,3) = scale*p
    if (sample >= 6) then
      a(1,2) = cmplx(delta - 1d0, -4d0, kind=8)
      a(2,3) = (-71d0,39d0)   ! (1+4i)*p
    endif
    a(3,4) = p
    do col=1,4
      do row=col+1,4
        a(row,col) = -a(col,row)
      enddo
    enddo
    call zsktf2('U','N',4,a,4,ipiv,info)
    if (info /= merge(1, 0, delta == 0d0) .or. any(ipiv /= [1,2,3,4])) error stop 'unexpected pivot'
    ! After ZSCAL, multiplying the unit entry by the reciprocal exposes alpha.
    pf = a(1,2)*a(3,4)
    print '(A,I0,A,2ES26.17,A,2ES26.17)', 'info=', info, ' alpha=', a(1,4), ' Pf=', pf
    if (.not. (abs(a(1,4)*p-1d0) <= 8*epsilon(1d0))) error stop 'invalid reciprocal'
    if (sample >= 2) then
      if (.not. (abs(pf-delta*p) <= 8*epsilon(1d0)*abs(delta*p))) error stop 'lost cancellation'
    endif
  enddo
end program fsz_divide
