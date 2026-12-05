! The space-time correlation accumulator against its exact answer.
!
! Each mode is driven as f(t) = A exp(-i omega t), with omega depending on the
! component and on kx, at deliberately uneven sample times.  For lag j the
! accumulator must then hold, averaged over its pairs (k - j, k),
!
!   S(kx, j) = sum_kz |A|^2 * mean_k exp(-i omega (t_k - t_(k-j)))
!
! with the (kx, kz) = (0, 0) mode left out.  More samples than lags, so the
! ring wraps; planes on both walls and inside, so on two ranks the y split puts
! them on different ranks; and the file is written once, to exercise the
! gather.
program test_convvelo_stcorr
  use, intrinsic :: iso_c_binding
  use channel_setup, only: nPhi, ny0, nyN, nz, nx0, nxN, ny, V, sync_velocity_to_device, free_memory
  use ff_state, only: ni
  use convvelo_stcorr, only: configure_stcorr, init_stcorr, free_stcorr, stcorr_sample, &
                             copy_stcorr_average, stcorr_lag_count, write_stcorr_file
  use pressure_output, only: free_pressure_output
  use channel_driver, only: initialize
  use mpi_f08
  implicit none

  character(len=*), parameter :: config_file = "tests/channel/convvelo/dns.in"
  character(len=*), parameter :: restart_in = "tests/channel/convvelo/Dati.cart.out"
  integer(C_INT), parameter :: n_samples = 10, n_lags = 6
  real(C_DOUBLE), parameter :: tol = 1.0d-12

  real(C_DOUBLE) :: t_sample(0:n_samples - 1)
  integer(C_INT) :: plane_rows(4)
  complex(C_DOUBLE_COMPLEX), allocatable :: got(:, :)
  complex(C_DOUBLE_COMPLEX) :: expected, phase_mean
  real(C_DOUBLE) :: worst, err, energy, worst_global
  integer(C_INT) :: k, j, ic, ix, iy, iz, p, nfail, nfail_global, n_checked, n_checked_global
  integer :: ierror

  call run()

contains

  subroutine run()
    character(len=64) :: plane_list

    do k = 0, n_samples - 1
      ! Uneven on purpose: the lag of a pair is what its own two times say.
      t_sample(k) = 0.1d0*real(k, C_DOUBLE) + 0.013d0*real(mod(k*k, 3), C_DOUBLE)
    end do

    call initialize(config_file, restart_in)
    plane_rows = [0_C_INT, 1_C_INT, 5_C_INT, ny]
    write (plane_list, '(4(I0,1X))') plane_rows
    call configure_stcorr(trim(plane_list), n_lags, 0.1d0, 0.0d0, ni)
    call init_stcorr()

    do k = 0, n_samples - 1
      do ic = 1, 3 + nPhi
        do ix = nx0, nxN
          do iz = -nz, nz
            do iy = ny0 - 2, nyN + 2
              V(iy, iz, ix, ic) = amplitude(iy, iz, ix, ic)* &
                                  exp(cmplx(0.0d0, -omega(ic, ix)*t_sample(k), C_DOUBLE_COMPLEX))
            end do
          end do
        end do
      end do
      call sync_velocity_to_device()
      call stcorr_sample(t_sample(k))
    end do

    nfail = 0
    n_checked = 0
    worst = 0.0d0
    do j = 0, n_lags - 1
      if (stcorr_lag_count(j) /= int(n_samples - j, C_INT64_T)) then
        write (*, *) "FAIL: lag ", j, " has ", stcorr_lag_count(j), " pairs, expected ", n_samples - j
        nfail = nfail + 1
      end if
    end do

    allocate (got(nx0:nxN, 0:n_lags - 1))
    do p = 1, size(plane_rows)
      iy = plane_rows(p)
      if (.not. owned(iy)) cycle
      do ic = 1, 3 + nPhi
        call copy_stcorr_average(ic, p, got)
        do j = 0, n_lags - 1
          do ix = nx0, nxN
            phase_mean = (0.0d0, 0.0d0)
            do k = j, n_samples - 1
              phase_mean = phase_mean + exp(cmplx(0.0d0, -omega(ic, ix)*(t_sample(k) - t_sample(k - j)), C_DOUBLE_COMPLEX))
            end do
            phase_mean = phase_mean/real(n_samples - j, C_DOUBLE)
            energy = 0.0d0
            do iz = -nz, nz
              if (ix == 0 .and. iz == 0) cycle
              energy = energy + abs(amplitude(iy, iz, ix, ic))**2
            end do
            expected = energy*phase_mean
            err = abs(got(ix, j) - expected)/max(abs(expected), 1.0d0)
            worst = max(worst, err)
            n_checked = n_checked + 1
            if (err > tol) nfail = nfail + 1
          end do
        end do
      end do
    end do

    call write_stcorr_file("test_stcorr.bin")

    call MPI_Allreduce(nfail, nfail_global, 1, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, ierror)
    call MPI_Allreduce(n_checked, n_checked_global, 1, MPI_INTEGER, MPI_SUM, MPI_COMM_WORLD, ierror)
    call MPI_Allreduce(worst, worst_global, 1, MPI_DOUBLE_PRECISION, MPI_MAX, MPI_COMM_WORLD, ierror)
    ! Every plane must have been checked by exactly one rank.
    if (n_checked_global /= size(plane_rows)*(3 + nPhi)*n_lags*(nxN_global() + 1)) then
      nfail_global = nfail_global + 1
      write (*, *) "FAIL: checked ", n_checked_global, " values"
    end if

    write (*, '(A,ES12.5)') " worst relative error = ", worst_global
    if (nfail_global == 0) then
      write (*, *) "Convvelo space-time correlation PASSED"
    else
      write (*, *) "Convvelo space-time correlation FAILED, mismatches = ", nfail_global
    end if

    deallocate (got)
    call free_stcorr()
    call free_pressure_output()
    call free_memory(.true.)
    call MPI_Finalize()
    if (nfail_global /= 0) error stop 1
  end subroutine run

  logical function owned(row)
    integer(C_INT), intent(in) :: row
    owned = (row >= ny0 .and. row <= nyN)
    if (ny0 == 1 .and. row <= 0) owned = .true.
    if (nyN == ny - 1 .and. row >= ny) owned = .true.
  end function owned

  integer(C_INT) function nxN_global()
    integer :: ierr
    call MPI_Allreduce(nxN, nxN_global, 1, MPI_INTEGER, MPI_MAX, MPI_COMM_WORLD, ierr)
  end function nxN_global

  real(C_DOUBLE) function omega(component, ix)
    integer(C_INT), intent(in) :: component, ix
    omega = 3.0d0 + 1.75d0*real(component, C_DOUBLE) + 0.5d0*real(ix, C_DOUBLE)
  end function omega

  complex(C_DOUBLE_COMPLEX) function amplitude(iy, iz, ix, component)
    integer(C_INT), intent(in) :: iy, iz, ix, component
    amplitude = cmplx(1.0d0 + 0.125d0*real(component, C_DOUBLE) + 0.0625d0*real(iy, C_DOUBLE), &
                      0.5d0 + 0.03125d0*real(iz, C_DOUBLE) - 0.015625d0*real(ix, C_DOUBLE), &
                      C_DOUBLE_COMPLEX)
  end function amplitude

end program test_convvelo_stcorr
