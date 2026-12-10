#include "build_options.h"

! What the convection-velocity statistics (pipe_convvelo, the pipe expansion of
! common/io/convvelo_core.fypph) need from the pipe:
!
!   pipe_cv_deriv     d/dr or d2/dr2 of a spectral field, explicit five-point
!                     stencils on the stretched radial grid (fourth order for
!                     d/dr, third for d2/dr2): rows iy-2..iy+2, at the wall
!                     ny-4..ny; nodes below the axis are mirrored, f(-r_k) =
!                     parity (-1)^m f(r_k) (parity +1 for u, p, theta, -1 for
!                     v, w and their products by the rule of signs);
!   pipe_cv_pressure  the pressure of the last coupled solve (pipe_linsolve's
!                     pipe_p, kept once this module is initialised), or dp/dr;
!   pipe_cv_product   the product of two components of V through the pipe's
!                     own transforms (pipe_component_product).
!
! Rows outside 0..ny of the results are 0.  One y rank only (the stencils
! reach two rows into the neighbours, which the pipe does not exchange).
module pipe_convvelo_ops

  use, intrinsic :: iso_c_binding
  use ff_grid, only: ny, nz, ny0, nyN, nx0, nxN, nxd, nzB, has_terminal, y, npy_grid
  use pipe_linsolve, only: pipe_keep_pressure, pipe_p
  use pipe_rhs, only: pipe_component_product

  implicit none
  private

  public :: pipe_cv_init, pipe_cv_free, pipe_cv_deriv, pipe_cv_pressure, pipe_cv_product

  ! wd(iy, j, order): weight of node kd(iy) + j (j = 0..4) in the derivative of
  ! that order at row iy; kd < 0 marks a mirrored node
  real(C_DOUBLE), allocatable, save :: wd(:, :, :)
  integer(C_INT), allocatable, save :: kd(:)
  real(C_DOUBLE), allocatable, save :: rx0(:, :, :), rx1(:, :, :)
  logical, save :: cv_ready = .false.

contains

  subroutine pipe_cv_init()
    real(C_DOUBLE) :: x(0:4), c(0:4, 0:2)
    integer(C_INT) :: iy, j, k0
    if (cv_ready) return
    if (npy_grid /= 1) then
      if (has_terminal) print *, 'ERROR: the pipe convvelo statistics need CHANNEL_NPY=1'
      error stop 1
    end if
    allocate (wd(0:ny, 0:4, 1:2), kd(0:ny))
    do iy = 0, ny
      k0 = min(iy - 2, ny - 4)
      kd(iy) = k0
      do j = 0, 4
        x(j) = sign(1.0d0, real(k0 + j, C_DOUBLE))*y(abs(k0 + j))
      end do
      call fornberg(y(iy), x, c)
      wd(iy, :, 1) = c(:, 1)
      wd(iy, :, 2) = c(:, 2)
    end do
    allocate (pipe_p(ny0 - 2:nyN + 2, -nz:nz, nx0:nxN))
    pipe_p = 0
    allocate (rx0(2*(nxd + 1), nzB, ny0 - 2:nyN + 2), rx1(2*(nxd + 1), nzB, ny0 - 2:nyN + 2))
    !$omp target enter data map(to: wd, kd, pipe_p) map(alloc: rx0, rx1)
    pipe_keep_pressure = .true.
    cv_ready = .true.
  end subroutine pipe_cv_init

  subroutine pipe_cv_free()
    if (.not. cv_ready) return
    !$omp target exit data map(delete: wd, kd, pipe_p, rx0, rx1)
    deallocate (wd, kd, pipe_p, rx0, rx1)
    pipe_keep_pressure = .false.
    cv_ready = .false.
  end subroutine pipe_cv_free

  ! Weights c(j, d) of the d-th derivative at z from the values at x(0:4)
  ! (Fornberg 1988).
  subroutine fornberg(z, x, c)
    real(C_DOUBLE), intent(in) :: z, x(0:4)
    real(C_DOUBLE), intent(out) :: c(0:4, 0:2)
    real(C_DOUBLE) :: c1, c2, c3, c4, c5
    integer :: i, j, k, mn
    c = 0.0d0
    c1 = 1.0d0
    c4 = x(0) - z
    c(0, 0) = 1.0d0
    do i = 1, 4
      mn = min(i, 2)
      c2 = 1.0d0
      c5 = c4
      c4 = x(i) - z
      do j = 0, i - 1
        c3 = x(i) - x(j)
        c2 = c2*c3
        if (j == i - 1) then
          do k = mn, 1, -1
            c(i, k) = c1*(k*c(i - 1, k - 1) - c5*c(i - 1, k))/c2
          end do
          c(i, 0) = -c1*c5*c(i - 1, 0)/c2
        end if
        do k = mn, 1, -1
          c(j, k) = (c4*c(j, k) - k*c(j, k - 1))/c3
        end do
        c(j, 0) = c4*c(j, 0)/c3
      end do
      c1 = c2
    end do
  end subroutine fornberg

  ! df = d^order f / dr^order (order 1, 2); par: f(-r) = par (-1)^m f(r).
  subroutine pipe_cv_deriv(order, f, df, par)
    integer(C_INT), intent(in) :: order, par
    complex(C_DOUBLE_COMPLEX), intent(in) :: f(ny0 - 2:nyN + 2, -nz:nz, nx0:nxN)
    complex(C_DOUBLE_COMPLEX), intent(out) :: df(ny0 - 2:nyN + 2, -nz:nz, nx0:nxN)
    integer(C_INT) :: ix, iz, iy, j, k, l_ny, l_nz, l_nx0, l_nxN, lo, hi, l_ord, l_par
    real(C_DOUBLE) :: sg
    complex(C_DOUBLE_COMPLEX) :: s
    if (order < 1 .or. order > 2) error stop 'pipe_cv_deriv: order 1 or 2'
    l_ny = ny; l_nz = nz; l_nx0 = nx0; l_nxN = nxN; lo = ny0 - 2; hi = nyN + 2
    l_ord = order; l_par = par
    !$omp target teams distribute parallel do collapse(3) default(none) &
    !$omp shared(f, df, wd, kd, l_ny, l_nz, l_nx0, l_nxN, lo, hi, l_ord, l_par) private(ix, iz, iy, j, k, sg, s)
    do ix = l_nx0, l_nxN
      do iz = -l_nz, l_nz
        do iy = lo, hi
          s = 0
          if (iy >= 0 .and. iy <= l_ny) then
            ! the mirror sign par (-1)^m
            sg = real(l_par, C_DOUBLE)*merge(1.0d0, -1.0d0, mod(abs(iz), 2) == 0)
            do j = 0, 4
              k = kd(iy) + j
              if (k < 0) then
                s = s + wd(iy, j, l_ord)*sg*f(-k, iz, ix)
              else
                s = s + wd(iy, j, l_ord)*f(k, iz, ix)
              end if
            end do
          end if
          df(iy, iz, ix) = s
        end do
      end do
    end do
  end subroutine pipe_cv_deriv

  ! out = p (dpdr false) or dp/dr of the last solve.
  subroutine pipe_cv_pressure(out, dpdr)
    complex(C_DOUBLE_COMPLEX), intent(out) :: out(ny0 - 2:nyN + 2, -nz:nz, nx0:nxN)
    logical, intent(in) :: dpdr
    integer(C_INT) :: ix, iz, iy, l_nz, l_nx0, l_nxN, lo, hi
    if (.not. cv_ready) error stop 'pipe_cv_pressure: pipe_cv_init first'
    if (dpdr) then
      call pipe_cv_deriv(1, pipe_p, out, 1)
      return
    end if
    l_nz = nz; l_nx0 = nx0; l_nxN = nxN; lo = ny0 - 2; hi = nyN + 2
    !$omp target teams distribute parallel do collapse(3) default(none) &
    !$omp shared(out, pipe_p, l_nz, l_nx0, l_nxN, lo, hi) private(ix, iz, iy)
    do ix = l_nx0, l_nxN
      do iz = -l_nz, l_nz
        do iy = lo, hi
          out(iy, iz, ix) = pipe_p(iy, iz, ix)
        end do
      end do
    end do
  end subroutine pipe_cv_pressure

  ! out = the product of components c0 and c1 of V.
  subroutine pipe_cv_product(c0, c1, out)
    integer(C_INT), intent(in) :: c0, c1
    complex(C_DOUBLE_COMPLEX), intent(out) :: out(ny0 - 2:nyN + 2, -nz:nz, nx0:nxN)
    if (.not. cv_ready) error stop 'pipe_cv_product: pipe_cv_init first'
    call pipe_component_product(c0, c1, rx0, rx1, out)
  end subroutine pipe_cv_product

end module pipe_convvelo_ops
