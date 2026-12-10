#include "build_options.h"

! The implicit solve of the active scalar theta (pipe_grid: pipe_scalar) for
! one Runge-Kutta substep, per Fourier mode (ix, m) on the rows iy0(m)..ny:
!
!   row iy0(m)           axis closure, u's: sum_j dc(|m|, PU, j) theta(iy0 + j) = 0
!                        (theta has the parity of the axial velocity);
!   iy0(m)+1 .. ny-1     a_i theta(i-1) + b_i theta(i) + c_i theta(i+1) = f_i with
!                        sum_j (d0 r - lambda kappa lapl)_j, the axial momentum's
!                        operator with kappa for ni (and its CHANNEL_PIPE_AXIS=limit
!                        term for |m| = 1), f = prhs(:, :, :, 4);
!   ny (the wall)        tbc=temperature: theta = th_tw (mean mode), 0 (others);
!                        tbc=flux: d1n . theta(ny-2:ny) = qwm(m) for ix = 0 (th_qw
!                        times the m-th coefficient of the flux shape th_qshape;
!                        uniform: the mean mode only), 0 for ix /= 0, with
!                        theta(ny-2) eliminated through row ny-1.
!
! A three-point system, solved by a Thomas sweep from the wall towards the axis,
! theta(i) = g_i - l_i theta(i-1), the closure giving theta(iy0) directly from
! the relations of rows iy0+1 and iy0+2, then the substitution back towards the
! wall.  Not dns-pipe code (dns-pipe has no scalar), so the order of operations
! is free.
!
! Distributed in y like pipe_linsolve, with the same two sweeps but one batch:
!   wall -> axis: the rank above sends, per line that reaches this rank, (l, g)
!     of its first row (and of its second for lines whose axis row is this
!     rank's last row, iy0 = py_hi), and the axis values of the lines that start
!     on its first row (iy0 = py_hi + 1), this rank's upper ghost row;
!   axis -> wall: the rank below sends theta of its last row (the lower ghost
!     row, and the start of the substitution).
! V(:, :, :, 4) is then complete on py_lo-1..py_hi+1.
!
! tbc=temperature: after the solve the mean mode gets as much of theta_c, the
! response of its system to a unit uniform source (homogeneous wall value), as
! brings the volume mean 2 integral(theta r dr) to th_tb -- the scalar's version
! of the flow-rate correction.  The source this implies is th_q (per unit time
! of the substep's implicit part, diagnostic only).
!
! One GPU thread per line; TL and TG hold line l = CB*c + q of block c in
! TL(q, iy, c), so that the lanes of a wavefront touch neighbouring words.
module pipe_tsolve

  use, intrinsic :: iso_c_binding
  use ff_grid
  use ff_state
  use pipe_grid
  use pipe_fields, only: prhs
  use pipe_flowrate, only: pipe_yz_all
  use mpi_f08
  use mpi_transpose, only: MPI_COMM_Y

  implicit none
  private

  public :: pipe_tsolve_run, pipe_tsolve_free

  integer, parameter :: CB = 64, PU = 1
  integer, parameter :: TAG_TDOWN = 731, TAG_TUP = 732, TAG_TCDOWN = 733, TAG_TCUP = 734

  logical, save :: have_layout = .false.
  integer(C_INT), save :: lay_lo = -1, lay_hi = -1, lay_nx0 = -1, lay_nxN = -1, lay_nz = -1, lay_ny = -1
  integer(C_INT), save :: nl = 0, ngr = 0, ngs = 0
  integer(C_INT), save :: n_dr = 0, n_ds = 0, n_ur = 0, n_us = 0
  ! per line: ix, m, the first own row, and the offsets of its slots (-1: none)
  !   odr  in the message from above (3 reals: l, Re g, Im g; 6 when iy0 = py_hi)
  !   ods  in the message to the rank below (lines with iy0 <= py_lo - 1)
  !   our  in the message from below (2 reals; lines with iy0 <= py_lo - 1)
  !   ogs  in the ghost part of the message to the rank below (iy0 = py_lo)
  integer(C_INT), allocatable, save :: lix(:), lm(:), ln0(:), odr(:), ods(:), our(:), ogs(:)
  ! the lines with iy0 = py_hi + 1 (ghost values from above, after the slots)
  integer(C_INT), allocatable, save :: gix(:), giz(:)
  real(C_DOUBLE), allocatable, save :: TL(:, :, :)
  complex(C_DOUBLE_COMPLEX), allocatable, save :: TG(:, :, :)
  real(C_DOUBLE), allocatable, save :: b_dr(:), b_ds(:), b_ur(:), b_us(:)
  real(C_DOUBLE), save :: d1nl(-1:1) = 0.0d0
  ! the wall flux of the ix = 0 lines per azimuthal mode (tbc=flux)
  complex(C_DOUBLE_COMPLEX), allocatable, save :: qwm(:)

contains

  subroutine make_layout()
    integer(C_INT) :: ix, iz, l, g
    if (have_layout) then
      if (lay_lo == py_lo .and. lay_hi == py_hi .and. lay_nx0 == nx0 .and. lay_nxN == nxN .and. &
          lay_nz == nz .and. lay_ny == ny) return
      call pipe_tsolve_free()
    end if
    lay_lo = py_lo; lay_hi = py_hi; lay_nx0 = nx0; lay_nxN = nxN; lay_nz = nz; lay_ny = ny
    nl = 0
    do ix = nx0, nxN
      do iz = -nz, nz
        if (iy0(iz) <= py_hi) nl = nl + 1
      end do
    end do
    allocate (lix(max(1, nl)), lm(max(1, nl)), ln0(max(1, nl)), odr(max(1, nl)), ods(max(1, nl)), &
              our(max(1, nl)), ogs(max(1, nl)))
    odr = -1; ods = -1; our = -1; ogs = -1
    n_dr = 0; n_ds = 0; n_ur = 0; n_us = 0; ngs = 0
    l = 0
    do ix = nx0, nxN
      do iz = -nz, nz
        if (iy0(iz) > py_hi) cycle
        l = l + 1; lix(l) = ix; lm(l) = iz; ln0(l) = max(iy0(iz), py_lo)
        if (.not. py_last) then
          odr(l) = n_dr
          n_dr = n_dr + merge(6, 3, iy0(iz) == py_hi)
          n_us = n_us + 2
        end if
        if (.not. py_first .and. iy0(iz) <= py_lo - 1) then
          ods(l) = n_ds
          n_ds = n_ds + merge(6, 3, iy0(iz) == py_lo - 1)
          our(l) = n_ur
          n_ur = n_ur + 2
        end if
      end do
    end do
    ! the ghost parts: axis values of the lines that start on the first row of
    ! the rank above (received) and on this rank's first row (sent)
    ngr = 0
    if (.not. py_last) then
      do ix = nx0, nxN
        do iz = -nz, nz
          if (iy0(iz) == py_hi + 1) ngr = ngr + 1
        end do
      end do
    end if
    allocate (gix(max(1, ngr)), giz(max(1, ngr)))
    g = 0
    if (.not. py_last) then
      do ix = nx0, nxN
        do iz = -nz, nz
          if (iy0(iz) /= py_hi + 1) cycle
          g = g + 1; gix(g) = ix; giz(g) = iz
        end do
      end do
    end if
    if (.not. py_first) then
      do l = 1, nl
        if (iy0(lm(l)) /= py_lo) cycle
        ogs(l) = n_ds + 2*ngs
        ngs = ngs + 1
      end do
    end if
    allocate (TL(CB, py_lo:py_hi + 1, 0:(max(1, nl) - 1)/CB), TG(CB, py_lo:py_hi + 1, 0:(max(1, nl) - 1)/CB))
    allocate (b_dr(max(1, n_dr + 2*ngr)), b_ds(max(1, n_ds + 2*ngs)), b_ur(max(1, n_ur)), b_us(max(1, n_us)))
    d1nl = d1n
    allocate (qwm(-nz:nz))
    do iz = -nz, nz
      qwm(iz) = th_qw*pipe_qshape_coef(iz)
    end do
    !$omp target enter data map(to: lix, lm, ln0, odr, ods, our, ogs, gix, giz, dc, qwm)
    !$omp target enter data map(alloc: TL, TG, b_dr, b_ds, b_ur, b_us)
    have_layout = .true.
  end subroutine make_layout

  subroutine pipe_tsolve_free()
    if (.not. have_layout) return
    !$omp target exit data map(delete: lix, lm, ln0, odr, ods, our, ogs, gix, giz, dc, qwm)
    !$omp target exit data map(delete: TL, TG, b_dr, b_ds, b_ur, b_us)
    deallocate (qwm)
    deallocate (lix, lm, ln0, odr, ods, our, ogs, gix, giz, TL, TG, b_dr, b_ds, b_ur, b_us)
    have_layout = .false.
  end subroutine pipe_tsolve_free

  ! The scalar's implicit solve with lambda = RK_A(k)/60 deltat.
  subroutine pipe_tsolve_run(lambda)
    real(C_DOUBLE), intent(in) :: lambda
    integer :: ierr
    if (.not. pipe_scalar) return
    call make_layout()
    ! wall -> axis
    if (.not. py_last) then
      call MPI_Recv(b_dr, n_dr + 2*ngr, MPI_DOUBLE_PRECISION, ipy + 1, TAG_TDOWN, MPI_COMM_Y, MPI_STATUS_IGNORE, ierr)
      !$omp target update to(b_dr)
      call unpack_ghost()
    end if
    call sweep_down(lambda)
    if (.not. py_first) then
      call pack_down()
      !$omp target update from(b_ds)
      call MPI_Send(b_ds, n_ds + 2*ngs, MPI_DOUBLE_PRECISION, ipy - 1, TAG_TDOWN, MPI_COMM_Y, ierr)
      call MPI_Recv(b_ur, n_ur, MPI_DOUBLE_PRECISION, ipy - 1, TAG_TUP, MPI_COMM_Y, MPI_STATUS_IGNORE, ierr)
      !$omp target update to(b_ur)
    end if
    ! axis -> wall
    call sweep_up()
    if (.not. py_last) then
      call pack_up()
      !$omp target update from(b_us)
      call MPI_Send(b_us, n_us, MPI_DOUBLE_PRECISION, ipy + 1, TAG_TUP, MPI_COMM_Y, ierr)
    end if
    if (.not. th_flux .and. has_average) call correct_mean(lambda)
  end subroutine pipe_tsolve_run

  ! (l, g) of every own row and of the top row, per line.
  subroutine sweep_down(lambda)
    real(C_DOUBLE), intent(in) :: lambda
    complex(C_DOUBLE_COMPLEX) :: f, g1, g2, gi, ff
    real(C_DOUBLE) :: a, b, c, l1, l2, li, piv, d0, drd, r, ri, lapl, cj, alpha, rm, e, fw, ca
    integer(C_INT) :: l, q, ib, ix, m, n0, iy, j
    integer(C_INT) :: l_nl, l_lo, l_hi, l_ny, l_top
    real(C_DOUBLE) :: l_alfa0, l_lam, l_ka, l_tw, l_q1, l_q2, l_d1n(-1:1)
    logical :: l_last, l_flux, l_axl, mean, pend
    l_nl = nl; l_lo = py_lo; l_hi = py_hi; l_ny = ny; l_top = py_hi + 1; l_last = py_last
    l_alfa0 = alfa0; l_lam = lambda; l_ka = th_kappa; l_tw = th_tw; l_flux = th_flux
    l_axl = axis_limit; l_q1 = axq(1); l_q2 = axq(2); l_d1n = d1nl
    !$omp target teams distribute parallel do default(none) &
    !$omp shared(TL, TG, lix, lm, ln0, odr, b_dr, iy0, dc, pder, y, rinv, prhs, qwm, l_nl, l_lo, l_hi, l_ny, l_top, &
    !$omp        l_last, l_alfa0, l_lam, l_ka, l_tw, l_flux, l_axl, l_q1, l_q2, l_d1n) &
    !$omp private(l, q, ib, ix, m, n0, iy, j, f, g1, g2, gi, ff, a, b, c, l1, l2, li, piv, d0, drd, r, ri, &
    !$omp         lapl, cj, alpha, rm, e, fw, ca, mean, pend)
    do l = 1, l_nl
      q = mod(l - 1, CB) + 1; ib = (l - 1)/CB
      ix = lix(l); m = lm(l); n0 = ln0(l)
      alpha = l_alfa0*ix; rm = real(m, C_DOUBLE)
      mean = ix == 0 .and. m == 0
      l2 = 0.0d0; g2 = 0.0d0
      ! the top row: the wall (tbc=flux: built with row ny-1 below) or the rank above
      pend = l_last .and. l_flux
      if (l_last) then
        l1 = 0.0d0; g1 = merge(l_tw, 0.0d0, mean .and. .not. l_flux)
      else
        l1 = b_dr(odr(l) + 1); g1 = dcmplx(b_dr(odr(l) + 2), b_dr(odr(l) + 3))
        if (iy0(m) == l_hi) then
          l2 = b_dr(odr(l) + 4); g2 = dcmplx(b_dr(odr(l) + 5), b_dr(odr(l) + 6))
        end if
      end if
      TL(q, l_top, ib) = l1; TG(q, l_top, ib) = g1
      do iy = l_hi, n0, -1
        if (iy > iy0(m)) then
          a = 0.0d0; b = 0.0d0; c = 0.0d0
          do j = -1, 1
            d0 = pder(iy, 0, j); drd = pder(iy, 2, j); r = y(iy + j); ri = rinv(iy + j)
            lapl = drd - d0*(alpha**2*r + rm**2*ri)
            cj = d0*r - l_lam*l_ka*lapl
            if (j == -1) a = cj
            if (j == 0) b = cj
            if (j == 1) c = cj
          end do
          if (l_axl .and. iy == 1 .and. iy0(m) == 0 .and. abs(m) == 1) then
            ca = l_lam*l_ka*pder(1, 0, -1)*rm**2
            b = b + ca*l_q1; c = c + ca*l_q2
          end if
          f = prhs(iy, m, ix, 4)
          if (pend) then
            ! iy = ny - 1: the wall row d1n . theta(ny-2:ny) = qw with theta(ny-2)
            ! eliminated through this row
            e = l_d1n(0) - l_d1n(-1)*b/a
            fw = l_d1n(1) - l_d1n(-1)*c/a
            ff = merge(qwm(m), (0.0d0, 0.0d0), ix == 0) - l_d1n(-1)*f/a
            l1 = e/fw; g1 = ff/fw
            TL(q, l_top, ib) = l1; TG(q, l_top, ib) = g1
            pend = .false.
          end if
          piv = b - c*l1
          li = a/piv; gi = (f - c*g1)/piv
        else
          ! the closure: theta(iy0 + 1) = g1 - l1 theta(iy0), theta(iy0 + 2) = g2 - l2 theta(iy0 + 1)
          gi = -(dc(abs(m), PU, 1)*g1 + dc(abs(m), PU, 2)*(g2 - l2*g1)) &
               /(dc(abs(m), PU, 0) - dc(abs(m), PU, 1)*l1 + dc(abs(m), PU, 2)*l2*l1)
          li = 0.0d0
        end if
        TL(q, iy, ib) = li; TG(q, iy, ib) = gi
        l2 = l1; g2 = g1; l1 = li; g1 = gi
      end do
    end do
  end subroutine sweep_down

  ! (l, g) of the first own row (and the second where the rank below closes its
  ! axis row with them) per line that reaches below, then the axis values of the
  ! lines that start on the first own row.
  subroutine pack_down()
    integer(C_INT) :: l, q, ib, o, l_nl, l_lo
    l_nl = nl; l_lo = py_lo
    !$omp target teams distribute parallel do default(none) shared(TL, TG, lm, iy0, ods, ogs, b_ds, l_nl, l_lo) &
    !$omp private(l, q, ib, o)
    do l = 1, l_nl
      q = mod(l - 1, CB) + 1; ib = (l - 1)/CB
      o = ods(l)
      if (o >= 0) then
        b_ds(o + 1) = TL(q, l_lo, ib)
        b_ds(o + 2) = dreal(TG(q, l_lo, ib)); b_ds(o + 3) = dimag(TG(q, l_lo, ib))
        if (iy0(lm(l)) == l_lo - 1) then
          b_ds(o + 4) = TL(q, l_lo + 1, ib)
          b_ds(o + 5) = dreal(TG(q, l_lo + 1, ib)); b_ds(o + 6) = dimag(TG(q, l_lo + 1, ib))
        end if
      end if
      o = ogs(l)
      if (o >= 0) then
        ! the axis row: l = 0, theta = g
        b_ds(o + 1) = dreal(TG(q, l_lo, ib)); b_ds(o + 2) = dimag(TG(q, l_lo, ib))
      end if
    end do
  end subroutine pack_down

  ! The upper ghost row of the lines that start on the first row of the rank above.
  subroutine unpack_ghost()
    integer(C_INT) :: g, o, l_ngr, l_top, l_ndr
    l_ngr = ngr; l_top = py_hi + 1; l_ndr = n_dr
    !$omp target teams distribute parallel do default(none) shared(V, gix, giz, b_dr, l_ngr, l_top, l_ndr) &
    !$omp private(g, o)
    do g = 1, l_ngr
      o = l_ndr + 2*(g - 1)
      V(l_top, giz(g), gix(g), 4) = dcmplx(b_dr(o + 1), b_dr(o + 2))
    end do
  end subroutine unpack_ghost

  ! theta(i) = g_i - l_i theta(i-1) from the axis row (or the last row of the
  ! rank below) up to the top row, into V.
  subroutine sweep_up()
    complex(C_DOUBLE_COMPLEX) :: x
    integer(C_INT) :: l, q, ib, ix, m, n0, iy, o, l_nl, l_lo, l_top
    l_nl = nl; l_lo = py_lo; l_top = py_hi + 1
    !$omp target teams distribute parallel do default(none) &
    !$omp shared(TL, TG, V, lix, lm, ln0, our, b_ur, l_nl, l_lo, l_top) private(l, q, ib, ix, m, n0, iy, o, x)
    do l = 1, l_nl
      q = mod(l - 1, CB) + 1; ib = (l - 1)/CB
      ix = lix(l); m = lm(l); n0 = ln0(l)
      x = 0.0d0
      o = our(l)
      if (o >= 0) then
        x = dcmplx(b_ur(o + 1), b_ur(o + 2))
        V(l_lo - 1, m, ix, 4) = x
      end if
      do iy = n0, l_top
        x = TG(q, iy, ib) - TL(q, iy, ib)*x
        V(iy, m, ix, 4) = x
      end do
    end do
  end subroutine sweep_up

  ! theta of the last own row, every line.
  subroutine pack_up()
    integer(C_INT) :: l, l_nl, l_hi
    l_nl = nl; l_hi = py_hi
    !$omp target teams distribute parallel do default(none) shared(V, lix, lm, b_us, l_nl, l_hi) private(l)
    do l = 1, l_nl
      b_us(2*l - 1) = dreal(V(l_hi, lm(l), lix(l), 4))
      b_us(2*l) = dimag(V(l_hi, lm(l), lix(l), 4))
    end do
  end subroutine pack_up

  ! tbc=temperature: the volume mean of theta back to th_tb with the response
  ! theta_c of the mean mode's system to a unit uniform source (on the host:
  ! one line, the same Thomas sweeps with MPI along the y ranks).
  subroutine correct_mean(lambda)
    real(C_DOUBLE), intent(in) :: lambda
    real(C_DOUBLE), allocatable :: tl1(:), tg1(:), tc(:), th(:)
    real(C_DOUBLE) :: a, b, c, f, cj, d0, piv, msg(2), coeff, x
    integer(C_INT) :: iy, j, flo, top
    integer :: ierr
    top = py_hi + 1
    flo = merge(0, py_lo - 1, py_first)
    allocate (tl1(flo:top), tg1(flo:top), tc(flo:top), th(flo:top))
    tl1 = 0.0d0; tg1 = 0.0d0; tc = 0.0d0
    ! wall -> axis (homogeneous wall value)
    tl1(top) = 0.0d0; tg1(top) = 0.0d0
    if (.not. py_last) then
      call MPI_Recv(msg, 2, MPI_DOUBLE_PRECISION, ipy + 1, TAG_TCDOWN, MPI_COMM_Y, MPI_STATUS_IGNORE, ierr)
      tl1(top) = msg(1); tg1(top) = msg(2)
    end if
    do iy = py_hi, max(py_lo, 1), -1
      a = 0.0d0; b = 0.0d0; c = 0.0d0; f = 0.0d0
      do j = -1, 1
        d0 = pder(iy, 0, j)
        cj = d0*y(iy + j) - lambda*th_kappa*(pder(iy, 2, j))     ! m = 0, alpha = 0
        if (j == -1) a = cj
        if (j == 0) b = cj
        if (j == 1) c = cj
        f = f + d0*y(iy + j)
      end do
      piv = b - c*tl1(iy + 1)
      tl1(iy) = a/piv; tg1(iy) = (f - c*tg1(iy + 1))/piv
    end do
    if (py_first) then
      ! the closure of the mean mode (iy0 = 0)
      tl1(0) = 0.0d0
      tg1(0) = -(dc(0, PU, 1)*tg1(1) + dc(0, PU, 2)*(tg1(2) - tl1(2)*tg1(1))) &
               /(dc(0, PU, 0) - dc(0, PU, 1)*tl1(1) + dc(0, PU, 2)*tl1(2)*tl1(1))
    else
      msg(1:2) = [tl1(py_lo), tg1(py_lo)]
      call MPI_Send(msg, 2, MPI_DOUBLE_PRECISION, ipy - 1, TAG_TCDOWN, MPI_COMM_Y, ierr)
    end if
    ! axis -> wall
    x = 0.0d0
    if (.not. py_first) then
      call MPI_Recv(x, 1, MPI_DOUBLE_PRECISION, ipy - 1, TAG_TCUP, MPI_COMM_Y, MPI_STATUS_IGNORE, ierr)
      tc(py_lo - 1) = x
    end if
    do iy = merge(0, py_lo, py_first), top
      x = tg1(iy) - tl1(iy)*x
      tc(iy) = x
    end do
    if (.not. py_last) call MPI_Send(tc(py_hi), 1, MPI_DOUBLE_PRECISION, ipy + 1, TAG_TCUP, MPI_COMM_Y, ierr)
    ! the mean mode from the device, corrected, and back
    !$omp target update from(V(flo:top, 0, 0, 4))
    th = dreal(V(flo:top, 0, 0, 4))
    coeff = (th_tb - 2*pipe_yz_all(th, flo))/(2*pipe_yz_all(tc, flo))
    do iy = flo, top
      V(iy, 0, 0, 4) = dcmplx(dreal(V(iy, 0, 0, 4)) + coeff*tc(iy), dimag(V(iy, 0, 0, 4)))
    end do
    !$omp target update to(V(flo:top, 0, 0, 4))
  end subroutine correct_mean

end module pipe_tsolve
