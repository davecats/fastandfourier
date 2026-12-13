#include "build_options.h"

! Space-time correlation of the fluctuations on a few wall-parallel planes.
!
! After Quadrio & Luchini (Phys. Fluids 15, 2219, 2003): the correlation at
! zero spanwise separation,
!
!   R(xi, tau) = <f'(x, z, t) f'(x + xi, z, t + tau)>
!              = sum_kx S(kx, tau) exp(i kx xi),
!   S(kx, tau) = sum_kz < conj(f(kx, kz, t)) f(kx, kz, t + tau) >,
!
! is kept as its streamwise spectrum S(kx, tau): one complex number per
! (kx, lag, component, plane).  It is the mean correlation, not resolved in kz.
! The peak of R at a fixed tau gives the convection velocity the way Kim &
! Hussain (1993) and Hetsroni et al. (2004) measure it, xi_max/tau; the slope
! at tau -> 0 is what the direct estimator of convvelo already returns.  The
! post-processing finds xi_max by Newton iteration on S, as Quadrio & Luchini
! do, so there is no grid quantisation of xi.
!
! Implementation.  Every dt sampling interval the chosen planes of every
! component are copied into slot mod(k, n_lags) of a device ring buffer, and the
! new sample is multiplied by the conjugate of each of the n_lags samples held
! there, lag j = 0 .. n_lags-1, summed over kz.  A pair is filed in the
! averaging window of its later sample, so the ring survives a write.  With
! adaptive deltat the samples land on the first step past each interval
! boundary: the actual lag of every pair is summed per lag bin and written as
! its mean (and range), so the post-processing uses the true lag.  With a fixed
! deltat that divides the interval the lags are exact.
!
! The (kx, kz) = (0, 0) mode -- the plane mean -- is zeroed on the way into the
! ring, so S is the correlation of the fluctuation about the instantaneous
! plane mean.
!
! The only access to the flow is a read of V on the sampling steps: enabling
! this does not change the solution.
module convvelo_stcorr

  use, intrinsic :: iso_c_binding
  use ff_grid, only: nx, ny, nz, nPhi, nx0, nxN, ny0, nyN, iproc, alfa0, beta0, y
  use channel_setup, only: V
  use mpi_f08

  implicit none
  private

  character(len=8), parameter :: stcorr_magic = "STCORR01"

  logical, save, public :: stcorr_enabled = .false.
  logical, save :: stcorr_initialized = .false.
  logical, save :: stcorr_dirty = .false.

  ! Configuration, identical on every rank.
  integer(C_INT), save :: n_planes = 0_C_INT
  integer(C_INT), allocatable, save :: plane_iy(:)
  integer(C_INT), save :: n_lags = 0_C_INT
  integer(C_INT), save :: n_comp = 0_C_INT
  real(C_DOUBLE), save :: stcorr_dt = -1.0d0
  real(C_DOUBLE), save :: stcorr_t_start = 0.0d0
  real(C_DOUBLE), save :: stcorr_ni = 0.0d0

  ! The planes this rank owns, by local number: their global iy and the
  ! global plane number they are written under.
  integer(C_INT), save :: n_local = 0_C_INT
  integer(C_INT), allocatable, save :: local_iy(:)
  integer(C_INT), allocatable, save :: local_plane(:)

  ! ring(ix, iz, plane, component, slot); corr(ix, lag, component, plane).
  ! ix first in both, so the lag kernel reads the ring coalesced.
  complex(C_DOUBLE_COMPLEX), allocatable, save :: ring(:, :, :, :, :)
  complex(C_DOUBLE_COMPLEX), allocatable, save :: corr(:, :, :, :)

  ! Host bookkeeping, identical on every rank because sampling is driven by
  ! the global time.
  real(C_DOUBLE), allocatable, save :: ring_time(:)
  integer(C_INT64_T), save :: n_taken = 0_C_INT64_T
  integer(C_INT64_T), allocatable, save :: n_pairs(:)
  real(C_DOUBLE), allocatable, save :: lag_sum(:), lag_min(:), lag_max(:)
  real(C_DOUBLE), save :: window_t0 = 0.0d0, window_t1 = 0.0d0

  public :: configure_stcorr, get_stcorr_memory_estimate, init_stcorr, free_stcorr
  public :: advance_stcorr, stcorr_sample, write_stcorr_file, reset_stcorr, stcorr_has_pending_output
  ! For the unit test.
  public :: copy_stcorr_average, stcorr_lag_count, stcorr_local_plane_count

contains

  ! Called from configure_convvelo with the [convvelo] keys already read.
  ! planes is a whitespace or comma separated list of global iy indices.
  subroutine configure_stcorr(planes, lags, dt_sample, t_start, reynolds)
    character(len=*), intent(in) :: planes
    integer(C_INT), intent(in) :: lags
    real(C_DOUBLE), intent(in) :: dt_sample, t_start, reynolds

    integer(C_INT) :: buffer(256), count, stat, i
    character(len=len(planes)) :: work

    stcorr_enabled = .false.
    if (len_trim(planes) == 0) return

    work = planes
    do i = 1, len(work)
      if (work(i:i) == ',') work(i:i) = ' '
    end do
    count = 0
    call parse_integer_list(work, buffer, count, stat)
    if (stat /= 0 .or. count == 0) error stop "configure_stcorr: stcorr_planes must be a list of integer y indices"
    if (any(buffer(1:count) < 0) .or. any(buffer(1:count) > ny)) &
      error stop "configure_stcorr: stcorr_planes must lie in 0 .. ny (the walls included, the ghost rows not)"
    if (lags < 1) error stop "configure_stcorr: stcorr_lags must be >= 1"
    if (dt_sample <= 0.0d0) error stop "configure_stcorr: stcorr_dt must be > 0"

    if (allocated(plane_iy)) deallocate (plane_iy)
    allocate (plane_iy(count))
    plane_iy = buffer(1:count)
    n_planes = count
    n_lags = lags
    stcorr_dt = dt_sample
    stcorr_t_start = t_start
    stcorr_ni = reynolds
    n_comp = 3_C_INT + nPhi
    stcorr_enabled = .true.
  end subroutine configure_stcorr

  ! List-directed integers, as many as there are; stat /= 0 on a bad token.
  subroutine parse_integer_list(text, values, count, stat)
    character(len=*), intent(in) :: text
    integer(C_INT), intent(out) :: values(:)
    integer(C_INT), intent(out) :: count
    integer, intent(out) :: stat

    integer :: pos, first, last, n

    count = 0
    stat = 0
    pos = 1
    n = len_trim(text)
    do while (pos <= n)
      do while (pos <= n)
        if (text(pos:pos) /= ' ') exit
        pos = pos + 1
      end do
      if (pos > n) exit
      first = pos
      do while (pos <= n)
        if (text(pos:pos) == ' ') exit
        pos = pos + 1
      end do
      last = pos - 1
      if (count >= size(values)) then
        stat = 1
        return
      end if
      count = count + 1
      read (text(first:last), *, iostat=stat) values(count)
      if (stat /= 0) return
    end do
  end subroutine parse_integer_list

  ! A plane belongs to the rank whose interior rows hold it; the wall rows go
  ! to the ranks that own the walls, the same rule convvelo_io writes by.  So
  ! every plane is accumulated by exactly one y slab.
  logical function owns_row(iy)
    integer(C_INT), intent(in) :: iy

    owns_row = (iy >= ny0 .and. iy <= nyN)
    if (ny0 == 1 .and. iy <= 0) owns_row = .true.
    if (nyN == ny - 1 .and. iy >= ny) owns_row = .true.
  end function owns_row

  integer(C_INT) function count_local_planes()
    integer(C_INT) :: p

    count_local_planes = 0
    do p = 1, n_planes
      if (owns_row(plane_iy(p))) count_local_planes = count_local_planes + 1_C_INT
    end do
  end function count_local_planes

  ! In doubles, as the driver counts.  Needs the decomposition, so it is only
  ! right after init_MPI -- which is where the driver asks.
  subroutine get_stcorr_memory_estimate(n_floats)
    integer(C_INT64_T), intent(out) :: n_floats
    integer(C_INT64_T) :: plane

    n_floats = 0_C_INT64_T
    if (.not. stcorr_enabled) return
    plane = int(nxN - nx0 + 1, C_INT64_T)*int(2*nz + 1, C_INT64_T)
    n_floats = 2_C_INT64_T*plane*int(count_local_planes(), C_INT64_T)*int(n_comp, C_INT64_T)*int(n_lags, C_INT64_T)
    n_floats = n_floats + 2_C_INT64_T*int(nxN - nx0 + 1, C_INT64_T)*int(n_lags, C_INT64_T)* &
               int(n_comp, C_INT64_T)*int(count_local_planes(), C_INT64_T)
  end subroutine get_stcorr_memory_estimate

  subroutine init_stcorr()
    integer(C_INT) :: p, q

    if (.not. stcorr_enabled .or. stcorr_initialized) return

    n_local = count_local_planes()
    allocate (local_iy(max(n_local, 1)), local_plane(max(n_local, 1)))
    local_iy = 0
    local_plane = 0
    q = 0
    do p = 1, n_planes
      if (owns_row(plane_iy(p))) then
        q = q + 1
        local_iy(q) = plane_iy(p)
        local_plane(q) = p
      end if
    end do

    allocate (ring(nx0:nxN, -nz:nz, max(n_local, 1), n_comp, 0:n_lags - 1))
    allocate (corr(nx0:nxN, 0:n_lags - 1, n_comp, max(n_local, 1)))
    ring = (0.0d0, 0.0d0)
    corr = (0.0d0, 0.0d0)
    !$omp target enter data map(to: ring, corr, local_iy)

    allocate (ring_time(0:n_lags - 1), n_pairs(0:n_lags - 1))
    allocate (lag_sum(0:n_lags - 1), lag_min(0:n_lags - 1), lag_max(0:n_lags - 1))
    ring_time = 0.0d0
    n_taken = 0_C_INT64_T
    stcorr_initialized = .true.
    call reset_stcorr()
  end subroutine init_stcorr

  ! Zeroes the window.  The ring and its fill count are kept: a pair whose
  ! earlier sample belongs to the previous window is still a valid pair.
  subroutine reset_stcorr()
    integer(C_INT) :: ix, j, ic, p

    if (.not. stcorr_initialized) return
    !$omp target teams distribute parallel do collapse(4) &
    !$omp shared(corr, n_local, n_comp, n_lags, nx0, nxN) private(p, ic, j, ix)
    do p = 1, max(n_local, 1)
      do ic = 1, n_comp
        do j = 0, n_lags - 1
          do ix = nx0, nxN
            corr(ix, j, ic, p) = (0.0d0, 0.0d0)
          end do
        end do
      end do
    end do
    n_pairs = 0_C_INT64_T
    lag_sum = 0.0d0
    lag_min = huge(1.0d0)
    lag_max = 0.0d0
    window_t0 = 0.0d0
    window_t1 = 0.0d0
    stcorr_dirty = .false.
  end subroutine reset_stcorr

  logical function stcorr_has_pending_output()
    stcorr_has_pending_output = stcorr_initialized .and. stcorr_dirty
  end function stcorr_has_pending_output

  ! Once per time step, after the step.
  subroutine advance_stcorr(time, deltat)
    real(C_DOUBLE), intent(in) :: time, deltat

    if (.not. stcorr_enabled) return
    if (.not. crossed_interval(time, deltat)) return
    call stcorr_sample(time)
  end subroutine advance_stcorr

  ! Takes one sample of the device copy of V at time `time` and files every
  ! pair it closes.
  subroutine stcorr_sample(time)
    real(C_DOUBLE), intent(in) :: time

    integer(C_INT) :: cur, n_valid, j, ic, p, ix, iz, slot, iy
    complex(C_DOUBLE_COMPLEX) :: acc
    real(C_DOUBLE) :: lag

    if (.not. stcorr_initialized) call init_stcorr()

    cur = int(modulo(n_taken, int(n_lags, C_INT64_T)), C_INT)
    n_valid = int(min(n_taken + 1_C_INT64_T, int(n_lags, C_INT64_T)), C_INT)

    if (n_local > 0) then
      ! V is already on the device (the solver keeps it there); the gather is
      ! one strided read of n_local rows per component.
      !$omp target teams distribute parallel do collapse(4) &
      !$omp shared(ring, V, local_iy, n_local, n_comp, cur, nx0, nxN, nz) private(ic, p, iz, ix, iy)
      do ic = 1, n_comp
        do p = 1, n_local
          do iz = -nz, nz
            do ix = nx0, nxN
              iy = local_iy(p)
              if (ix == 0 .and. iz == 0) then
                ring(ix, iz, p, ic, cur) = (0.0d0, 0.0d0)
              else
                ring(ix, iz, p, ic, cur) = V(iy, iz, ix, ic)
              end if
            end do
          end do
        end do
      end do

      !$omp target teams distribute parallel do collapse(4) &
      !$omp shared(ring, corr, n_local, n_comp, n_valid, n_lags, cur, nx0, nxN, nz) &
      !$omp private(p, ic, j, ix, iz, slot, acc)
      do p = 1, n_local
        do ic = 1, n_comp
          do j = 0, n_valid - 1
            do ix = nx0, nxN
              slot = modulo(cur - j, n_lags)
              acc = (0.0d0, 0.0d0)
              do iz = -nz, nz
                acc = acc + conjg(ring(ix, iz, p, ic, slot))*ring(ix, iz, p, ic, cur)
              end do
              corr(ix, j, ic, p) = corr(ix, j, ic, p) + acc
            end do
          end do
        end do
      end do
    end if

    ring_time(cur) = time
    do j = 0, n_valid - 1
      slot = modulo(cur - j, n_lags)
      lag = time - ring_time(slot)
      n_pairs(j) = n_pairs(j) + 1_C_INT64_T
      lag_sum(j) = lag_sum(j) + lag
      lag_min(j) = min(lag_min(j), lag)
      lag_max(j) = max(lag_max(j), lag)
    end do
    if (.not. stcorr_dirty) window_t0 = time
    window_t1 = time
    n_taken = n_taken + 1_C_INT64_T
    stcorr_dirty = .true.
  end subroutine stcorr_sample

  ! The same edge detector as convvelo, on the sampling interval.
  logical function crossed_interval(time, deltat)
    real(C_DOUBLE), intent(in) :: time, deltat

    crossed_interval = .false.
    if (time + 0.5d0*deltat < stcorr_t_start) return
    crossed_interval = floor((time + 0.5d0*deltat - stcorr_t_start)/stcorr_dt) > &
                       floor((time - 0.5d0*deltat - stcorr_t_start)/stcorr_dt)
  end function crossed_interval

  ! Collective.  Gathers the window onto rank 0 and writes it there:
  !
  !   char(8)   "STCORR01"
  !   int32     nx, ny, nz, n_planes, n_comp, n_lags, nPhi
  !   float64   alfa0, beta0, nu (= 1/Re), stcorr_dt, window_t0, window_t1
  !   int32     plane_iy(n_planes)
  !   float64   y(plane_iy)
  !   int64     n_pairs(n_lags)
  !   float64   lag_mean(n_lags), lag_min(n_lags), lag_max(n_lags)
  !   complex128 S(0:nx, 0:n_lags-1, n_comp, n_planes)   (Fortran order, kx fastest)
  !
  ! S is the window average of sum_kz conj(f(t)) f(t + lag) over the n_pairs of
  ! each lag, kx >= 0 only (the field is real, so S(-kx) = conj(S(kx))).
  ! Components are u, v, w, then the scalars, as in V.
  subroutine write_stcorr_file(filename)
    character(len=*), intent(in) :: filename

    complex(C_DOUBLE_COMPLEX), allocatable :: global(:, :, :, :)
    complex(C_DOUBLE_COMPLEX) :: unused(1)
    real(C_DOUBLE), allocatable :: lag_mean(:), lag_lo(:)
    real(C_DOUBLE) :: y_planes(max(n_planes, 1))
    integer(C_INT) :: p, q, j, unit_id
    integer :: ierror

    if (.not. stcorr_initialized) return

    !$omp target update from(corr)
    allocate (global(0:nx, 0:n_lags - 1, n_comp, n_planes))
    global = (0.0d0, 0.0d0)
    do q = 1, n_local
      p = local_plane(q)
      global(nx0:nxN, :, :, p) = corr(nx0:nxN, :, :, q)
    end do
    if (iproc == 0) then
      call MPI_Reduce(MPI_IN_PLACE, global, size(global), MPI_DOUBLE_COMPLEX, MPI_SUM, 0, MPI_COMM_WORLD, ierror)
    else
      call MPI_Reduce(global, unused, size(global), MPI_DOUBLE_COMPLEX, MPI_SUM, 0, MPI_COMM_WORLD, ierror)
    end if

    if (iproc == 0) then
      allocate (lag_mean(0:n_lags - 1), lag_lo(0:n_lags - 1))
      do j = 0, n_lags - 1
        if (n_pairs(j) > 0) then
          global(:, j, :, :) = global(:, j, :, :)/real(n_pairs(j), C_DOUBLE)
          lag_mean(j) = lag_sum(j)/real(n_pairs(j), C_DOUBLE)
          lag_lo(j) = lag_min(j)
        else
          lag_mean(j) = 0.0d0
          lag_lo(j) = 0.0d0
        end if
      end do
      do p = 1, n_planes
        y_planes(p) = y(plane_iy(p))
      end do
      open (newunit=unit_id, file=trim(filename), access="stream", form="unformatted", status="replace", action="write")
      write (unit_id) stcorr_magic
      write (unit_id) int(nx, C_INT32_T), int(ny, C_INT32_T), int(nz, C_INT32_T), int(n_planes, C_INT32_T), &
        int(n_comp, C_INT32_T), int(n_lags, C_INT32_T), int(nPhi, C_INT32_T)
      write (unit_id) alfa0, beta0, stcorr_ni, stcorr_dt, window_t0, window_t1
      write (unit_id) int(plane_iy, C_INT32_T)
      write (unit_id) y_planes(1:n_planes)
      write (unit_id) int(n_pairs, C_INT64_T)
      write (unit_id) lag_mean, lag_lo, lag_max
      write (unit_id) global
      close (unit_id)
      deallocate (lag_mean, lag_lo)
    end if
    deallocate (global)
  end subroutine write_stcorr_file

  ! The window average of one (component, global plane) on this rank's kx
  ! range, for the unit test.  Zero if the plane is not local.
  subroutine copy_stcorr_average(component, plane, out)
    integer(C_INT), intent(in) :: component, plane
    complex(C_DOUBLE_COMPLEX), intent(out) :: out(nx0:nxN, 0:n_lags - 1)
    integer(C_INT) :: q, j

    out = (0.0d0, 0.0d0)
    !$omp target update from(corr)
    do q = 1, n_local
      if (local_plane(q) /= plane) cycle
      do j = 0, n_lags - 1
        if (n_pairs(j) > 0) out(:, j) = corr(:, j, component, q)/real(n_pairs(j), C_DOUBLE)
      end do
    end do
  end subroutine copy_stcorr_average

  integer(C_INT64_T) function stcorr_lag_count(j)
    integer(C_INT), intent(in) :: j
    stcorr_lag_count = n_pairs(j)
  end function stcorr_lag_count

  integer(C_INT) function stcorr_local_plane_count()
    stcorr_local_plane_count = n_local
  end function stcorr_local_plane_count

  subroutine free_stcorr()
    if (.not. stcorr_initialized) return
    !$omp target exit data map(delete: ring, corr, local_iy)
    deallocate (ring, corr, local_iy, local_plane, ring_time, n_pairs, lag_sum, lag_min, lag_max)
    stcorr_initialized = .false.
    stcorr_dirty = .false.
    n_taken = 0_C_INT64_T
  end subroutine free_stcorr

end module convvelo_stcorr
