#include "build_options.h"

! Working precision of the xz transforms: VVdz (the z transforms, FFT/IFT),
! VVdx, rVVdx and products (the x transforms, RFT/HFT, the physical-space
! fields and their products), and the xz transpose buffers.
!
! C_DOUBLE unless CMake sets CHANNEL_SINGLE.  The kernels that fill VVdz from
! V and read the transformed products back into double arrays convert.
module fft_kinds
  use, intrinsic :: iso_c_binding, only: C_FLOAT, C_DOUBLE
  implicit none
#ifdef CHANNEL_SINGLE
  integer, parameter :: fk = C_FLOAT
#else
  integer, parameter :: fk = C_DOUBLE
#endif

  ! The relative accuracy against double-precision results that the tests
  ! accept in a CHANNEL_SINGLE build.  Their reference data are double results
  ! and their tolerances (1e-12 and below) are what a double build reaches.
  ! Every physical-space product rounded to float32 puts a single build ~1e-8
  ! .. 2e-6 from them (relative to the size of the field; up to 5e-6 at single
  ! points); with time stepping the CFL time step moves too.  1e-4 is ~60x the
  ! largest error seen and still far below a missed time step or a wrong term.
  ! A test accepts max(its own tolerance, fk_rtol * the size of the reference);
  ! zero in a double build, which checks exactly as before.
  real(C_DOUBLE), parameter :: fk_rtol = merge(1.0d-4, 0.0d0, fk == C_FLOAT)
end module fft_kinds
