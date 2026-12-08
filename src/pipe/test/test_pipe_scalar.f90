#include "build_options.h"

! The pipe with the active scalar, 11 steps from S0 (fields after 1..10) (the scalar from its mean
! profile): writes Runtime.dat, vfield<n>.dat and sfield<n>.dat in the working
! directory, for the comparison of several y splits with the one-rank run
! (tools/pipe/compare_fieldfiles.py, cmake/pipe_tests.cmake).
! Arguments: the deck, tests/pipe/data.
program test_pipe_scalar
  use pipe_driver
  implicit none
  character(len=4096) :: deck, dir
  call get_command_argument(1, deck)
  call get_command_argument(2, dir)
  call pipe_initialize(trim(deck), trim(dir)//'/S0.dat')
  call pipe_timeloop()
  call pipe_finalize()
end program test_pipe_scalar
