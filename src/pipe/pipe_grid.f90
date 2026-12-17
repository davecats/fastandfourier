#include "build_options.h"

! The pipe's own grid quantities, beyond what ff_grid already holds.
!
! The pipe reuses ff_grid's vocabulary with a cylindrical meaning:
!   x  axial (Fourier, alfa0 = alpha0, modes ix = 0..nx),
!   z  azimuthal (Fourier, integer wavenumber m = iz = -nz..nz, beta0 = 1),
!   y  radial: y(0) = 0 is the axis, y(ny) = 1 the wall; a = htcoef.
! nxd is the axial transform size; nzd is the *largest* azimuthal transform
! size, which sizes every buffer, while the transform of radius iy has
! nzdy(iy) points (dns-pipe's nzd(iy)).
!
! Mode m exists only on rows iy >= iy0(m) (iy0(-m) = iy0(m)): the azimuthal
! resolution is truncated towards the axis.  Row iy0(m) carries the axis
! closure (dc), the equations start at iy0(m) + 1.
!
! Declarations only and no `use` (see ff_state).  The arrays the kernels
! read are put on the device by pipe_rhs_init (enter data), as channel does
! with its own allocatable tables.
module pipe_grid

  use, intrinsic :: iso_c_binding

  implicit none

  ! First row of each azimuthal mode, for m = -nz..nz.
  integer(C_INT), allocatable, save :: iy0(:)
  ! Azimuthal transform size per radius, for iy = -1..ny+1 (the ghost rows
  ! copy their neighbour); 1/nzdy is the normalisation of that radius.
  integer(C_INT), allocatable, save :: nzdy(:)
  ! The largest azimuthal mode present at radius iy (iy = -1..ny+1).
  integer(C_INT), allocatable, save :: mmaxy(:)

  ! The three-point compact stencils of dns-pipe, per row iy = 1..ny-1 and
  ! offset j = -1..1:  pder(iy, 0, j) = d0 (the weighting of every equation),
  ! pder(iy, 1, j) = d1 (first derivative), pder(iy, 2, j) = drd (d/dr r d/dr).
  real(C_DOUBLE), allocatable, save :: pder(:, :, :)
  ! One-sided first derivative at the axis (d10) and at the wall (d1n), over
  ! rows 0..2 and ny-2..ny.
  real(C_DOUBLE), save :: d10(-1:1), d1n(-1:1)
  ! Axis closure: sum_j dc(|m|, ieq, j) f(iy0(m) + j) = 0, j = 0..2, for
  ! ieq = 0..3 = p, u, v, w.
  real(C_DOUBLE), allocatable, save :: dc(:, :, :)

  ! 1/r per row (0 on the axis), for iy = -1..ny+1.
  real(C_DOUBLE), allocatable, save :: rinv(:)
  ! CHANNEL_PIPE_AXIS=limit (axis_limit): in the equations of row 1, the axis
  ! value of f/r for an f that vanishes linearly at the axis (u for |m| = 1;
  ! v, w for m = 0 and |m| = 2) is f'(0) = axq(1) f(1) + axq(2) f(2) (the fit
  ! a r + b r^3), not 0 (dns-pipe, rinv(0) = 0: first order at the axis).
  logical, save :: axis_limit = .false.
  real(C_DOUBLE), save :: axq(2) = 0.0d0

  ! The rows this rank owns in y: py_lo..py_hi (ff_grid's ny0..nyN, plus
  ! the axis row 0 on the first y rank; the wall row ny belongs to the last y
  ! rank as a known boundary value).  Set by pipe_set_ownership.
  integer(C_INT), save :: py_lo = 0, py_hi = -1
  logical, save :: py_first = .true., py_last = .true.

  ! Physical parameters of the deck that the channel modules have no name for.
  real(C_DOUBLE), save :: u_conv = 0.0d0

  ! The active scalar theta (V(:, :, :, 4), nPhi = 1), when the deck sets Pr:
  !   d theta/dt + div(u theta) = kappa lapl theta + source,  kappa = ni/Pr,
  ! and the Boussinesq force th_ri*theta along +x in the axial momentum
  ! (gravity along -x; th_ri = Gr/Re^2, negative for opposed flow).
  !   th_flux (tbc=flux):  d theta/dr = th_qw at the wall (mean mode; 0 for the
  !     others) and the sink -th_gamma*u, th_gamma = kappa th_qw/meanflowx, which
  !     the wall flux balances (T = theta + th_gamma x, a pipe heated along x);
  !   tbc=temperature:     theta = th_tw at the wall (mean mode) and a uniform
  !     source, set after each solve so that the volume mean of theta stays th_tb.
  !   th_qshape (tbc=flux, deck key qshape): the azimuthal shape of the wall
  !     flux, th_qw times
  !       QSHAPE_UNIFORM   1;
  !       QSHAPE_HALFSINE  pi sin(phi) on 0 < phi < pi, 0 on the other half
  !                        (nekRS nrs_cht_pipe bccode 2), azimuthal mean 1:
  !         1 + pi/2 sin(phi) - 2 sum_{k = 2, 4, ...} cos(k phi)/(k^2 - 1),
  !       so the sink (mean flux) is that of the uniform case.
  logical, save :: pipe_scalar = .false., th_flux = .true.
  real(C_DOUBLE), save :: th_kappa = 0.0d0, th_ri = 0.0d0, th_gamma = 0.0d0
  real(C_DOUBLE), save :: th_qw = 0.0d0, th_tw = 0.0d0, th_tb = 0.0d0
  integer, parameter :: QSHAPE_UNIFORM = 0, QSHAPE_HALFSINE = 2
  integer, save :: th_qshape = QSHAPE_UNIFORM

contains

  ! The coefficient of exp(i m phi) of the wall-flux shape (th_qshape).
  pure function pipe_qshape_coef(m) result(c)
    integer, intent(in) :: m
    complex(C_DOUBLE_COMPLEX) :: c
    real(C_DOUBLE), parameter :: pi = acos(-1.0d0)
    c = merge((1.0d0, 0.0d0), (0.0d0, 0.0d0), m == 0)
    if (th_qshape /= QSHAPE_HALFSINE .or. m == 0) return
    if (abs(m) == 1) then
      c = dcmplx(0.0d0, -sign(1, m)*pi/4)     ! pi/2 sin(phi) = pi/2 (e^{i phi} - e^{-i phi})/(2i)
    else if (mod(m, 2) == 0) then
      c = dcmplx(-1.0d0/(real(m, C_DOUBLE)**2 - 1), 0.0d0)
    end if
  end function pipe_qshape_coef

end module pipe_grid
