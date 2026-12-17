# Pipe flow

The pipe geometry of F&F (`ff` with a `cyl.in` deck) is a port of dns-pipe (Luchini & Quadrio, CPL) to this code base: the same
discretisation (Fourier in the axial and azimuthal directions, three-point compact finite
differences in r, p, u, v, w solved together as 4x4 block-tridiagonal lines, azimuthal modes
truncated near the axis by iy0(m)), with F&F's transposes, FFTs and GPU kernels. Sources in
`src/pipe`; tests in `tests/pipe` (bit-for-bit against dns-pipe data, `ctest -R pipe`).

## Build and run

    cmake -B build -DCHANNEL_BUILD_PIPE=ON ...     # default ON with GNU Fortran (CPU) and nvfortran (NVIDIA)
    cmake --build build              # ff, and the links channel and pipe to it

`-DCHANNEL_SINGLE=ON` (GPU builds) runs the xz transforms, the products in physical space, the
transposes and the stored explicit terms in single precision, as for channel; the state, the
right-hand side and the r solve stay double (Re_tau 550, 1 MI300A: 475 -> 382 ms/step; after 13
steps from the same field the wall shear and energy differ from double by ~1e-10).

The run directory needs `cyl.in` (one of the decks here, renamed) and the start field named by
`restart_file`. Output: `Runtime.dat` (one line per step: time, wall shear -dU/dr, centreline
velocity, flow rate, fluctuation energy, CFL*deltat, deltat) and `vfield<n>.dat` every
`dt_field` (dns-pipe's field format; the counter restarts at 1 on every run).

    cp examples/pipe/retau180.in run/cyl.in
    python3 tools/pipe/initfield.py run/cyl.in run/init.dat --amp 0.05 --noise 1e-4
    cd run && CHANNEL_NPY=4 mpiexec -n 4 ../build/ff

Units: radius 1, `Re` = 1/nu, `meanflowx` = int u r dr = U_b/2, so `Re=5300`, `meanflowx=0.25`
is Re_b = U_b D/nu = 5300. `cflmax` > 0 adapts deltat; `time_from_restart=yes` continues the
time of the start field.

## Decks

| deck | grid nx x ny x nz | Re_b | Re_tau | use |
|---|---|---|---|---|
| `retau180.in` | 128 x 80 x 128, L = 4 pi R, htcoef 1.2 | 5300 | 180 | validation (El Khoury et al. 2013) |
| `retau550.in` | 384 x 224 x 384, L = 4 pi R, htcoef 1.5 | 19000 | 550 | dy+ 0.74 (wall) .. 4.1 (axis), dx+ 9, r dtheta+ 4.5 |
| `retau500.in` | 512 x 160 x 256, L = 8 pi R | 8500 | ~300 | benchmark (short) |
| `small.in`, `medium.in`, `big.in` | 32..256 | 5300 | 180 | benchmarks (fixed deltat, 10 steps) |

Re_tau 180 (`retau180.in`, averaged over t = 800..1800 = 34 R/u_tau): Re_tau 180.8 (El Khoury
181.1), U_c/U_b 1.309 (1.307), peak rms+ axial 2.668 (2.671), radial 0.863 (0.862), azimuthal
1.065 (1.064), uv+ 0.716 (0.716).

## Active scalar (heated pipe, buoyancy along the axis)

Optional deck keys (a deck without `Pr` runs as before, and dns-pipe ignores them):

| key | meaning |
|---|---|
| `Pr` | switches the scalar theta on; kappa = 1/(Re Pr) |
| `ri` | Boussinesq force `ri*theta` along +x (the flow direction): gravity along -x, `ri = Gr/Re^2`; negative for opposed flow (default 0: passive) |
| `tbc` | `flux` (default) or `temperature` |
| `qw` | `tbc=flux`: d theta/dr at the wall (mean mode; the fluctuations have zero wall gradient), with the sink `-gamma u`, `gamma = kappa qw/meanflowx`, which balances the wall flux (T = theta + gamma x, a pipe heated along x; needs `meanflowx`) |
| `qshape` | `tbc=flux`: azimuthal shape of the wall flux, `uniform` (default) or `halfsine`: `qw pi sin(phi)` on `0 < phi < pi`, 0 on the other half (nekRS bccode 2; azimuthal mean `qw`, so the sink is unchanged). Fourier series `1 + pi/2 sin(phi) - 2 sum_{k even} cos(k phi)/(k^2 - 1)`, applied per azimuthal mode of the `ix = 0` lines; laminar check `tools/pipe/check_scalar_halfsine.py` (theta_m = qw c_m r^|m|/|m| without buoyancy) |
| `tw`, `tb` | `tbc=temperature`: theta at the wall (mean mode; fluctuations 0) and the volume mean `2 int(theta r dr)`, held by a uniform source set after each solve |
| `scalar_restart_file` | theta's start field; default the restart file's name with `vfield` -> `sfield` if it exists, else the laminar profile (flux) or `tb` inside and `tw` at the wall |

Units as the velocity's: R = 1, `Re` = 1/ni.  `u_conv` must be 0.  Output: `sfield<n>.dat` next to
`vfield<n>.dat` (same header, y and iy0, then theta of rows 0..ny), and three more columns in
`Runtime.dat`: the mean wall value theta_w, the mixing-cup value theta_b = int(<u theta> r dr)/int(<u> r
dr) and Nu = 2 R q_w/(theta_w - theta_b) (q_w the mean wall gradient).

Checks: laminar fully developed states against a 1-D solve (`tools/pipe/check_scalar_laminar.py`:
Nu 48/11 for `tbc=flux` without buoyancy, 6 for `tbc=temperature` with the uniform source; with
`ri=0.1` the coupled profiles to 1.4e-4 at ny = 40, 3.3e-5 at ny = 80, second order from the one-sided
wall derivative of the flux condition), the y splits against one rank to round-off
(`test_pipe_scalar_*`), and `ri=0` leaves the velocity bit-identical (with deterministic FFT plans).
With `tbc=flux` the discrete wall flux and sink differ by O(dr^2), so theta drifts uniformly and
slowly (2e-5 per R/U_b at ny = 40, Re 100); the drift drops out of the buoyancy at a fixed flow rate
and out of Nu.

## Convection-velocity statistics

The channel's `[convvelo]` statistics (the same field catalogue, accumulators and file format,
`src/common/io/convvelo_core.fypph`), switched on in the deck:

| key | |
|---|---|
| `convvelo_dt_compute` | sampling interval (> 0 switches the statistics on) |
| `convvelo_t_start` | first sample time (default: the start time) |
| `convvelo_dt_write` | write `convvelo.<i>.bin` and restart the averages every this much time (default: once, at the end) |
| `convvelo_output_mode` | `full` (default), `minimal` or `none` |
| `convvelo_direct` | `true`: also the direct dt estimator fields |
| `convvelo_stcorr_planes` | rows iy (0 = axis .. ny = wall), comma separated, e.g. `40,36,30`: the space-time correlation S(kx, lag) on these radii, written as `stcorr.<i>.bin` with each `convvelo.<i>.bin` (the channel's `stcorr_planes`; the sum over kz is the sum over the azimuthal modes m, i.e. zero azimuthal separation); `postpro/stcorr.py` reads it |
| `convvelo_stcorr_dt` | its sampling interval (required with the planes) |
| `convvelo_stcorr_lags` | lags 0 .. n-1 in steps of `convvelo_stcorr_dt` (default 128) |
| `convvelo_stcorr_t_start` | first sample (default: `convvelo_t_start`) |

The fields are the time-averaged conj(a) b per (r, m, ix) with y read as r: `v_cross_dpdy` is
conj(v) dp/dr, `*_dy*` are radial derivatives (explicit five-point stencils on the stretched grid,
mirrored across the axis with the parity of the component), products are dealiased through each
radius's own azimuthal transform and kept to |m| <= mmax(r), and p is the pressure of the last
coupled solve (half its p unknown: the solve's pressure carries the implicit weight alpha_k dt, the
explicit terms it balances 2 alpha_k dt).  The layout file is `convvelo.bin.fields`.  One y rank only
(`CHANNEL_NPY=1`).  `test_pipe_convvelo` checks one sample with `tools/pipe/check_convvelo.py`
(cross-correlations, derivatives and products to round-off against the field file, the pressure to
0.5 % against the mean radial momentum balance dP/dr = -(r <vv>)'/r + <ww>/r).

## Environment

| variable | meaning |
|---|---|
| `CHANNEL_NPY` | ranks in r (the others split x and z) |
| `CHANNEL_PIPE_YSPLIT` | rows per r rank: `cost[:f]` (default, f = 0.58: solve cost by lines per row, rhs uniform), `uniform`, `fft`, or a list of first rows |
| `CHANNEL_PIPE_AXIS` | `limit` (default): row 1 uses the r -> 0 limits of the viscous 1/r terms (second order at the axis); `ref`: dns-pipe's rows (first order there; the tests use it) |
| `CHANNEL_PIPE_CFL` | `ref` (default, dns-pipe): maxima of \|u\|/dx, \|v\|/dr, \|w\|/(r dtheta) per radius taken separately and added; `point`: added at each point, as F&F's channel solver does. `point` with `cflmax=1.0` gives ~1.5x larger steps and ran stably at Re_tau 180 |
| `CHANNEL_PIPE_CFL_DIAG=1` | print the CFL terms of the limiting rows (every 200 steps) |
| `CHANNEL_PIPE_TIMING=1` | mean wall time per step of each stage at the end |
| `CHANNEL_PIPE_SOLVE_BATCHES`, `CHANNEL_PIPE_SOLVE_TIMING=1` | batches of the pipelined r solve; its timing |
| `CHANNEL_PIPE_TWIST=n` | twisted solve: the first n y ranks eliminate from the axis up, the others from the wall down, meeting between ranks n-1 and n (default 0: off; not with `CHANNEL_PIPE_REUSE`). Re_tau 1000 on 4 GPUs: n = 2 with `CHANNEL_PIPE_YSPLIT=cost:0.80`, 8 batches, 516 ms/step vs 550 untwisted (best split `cost:0.70`) |
| `CHANNEL_PIPE_FFT` | dealiased transform sizes: `smooth` (default: the smallest 2^a 3^b 5^c with 2 nxd >= 3 nx + 1, nzd >= 3 M + 1), `ref` (dns-pipe's 2^k or 3 2^k from 3 nx, 3 M; the tests use it), `pow2` |
| `CHANNEL_PIPE_REUSE=1` | keep the solve's factorisations of the last three lambdas (the RK substeps at a fixed deltat) and solve only the right-hand side when one recurs; about 6.4x the band memory (Re_tau 550 on 4 GPUs: ~17-20 GB per rank, 153 -> 135 ms/step) |
| `CHANNEL_PIPE_DT_BAND=f` | with `cflmax`: hold deltat while CFL*deltat stays in [f, 1]*cflmax, then reset it to the band middle (for `CHANNEL_PIPE_REUSE`; default: deltat = cflmax/CFL every step) |

Performance (MI300A, amdflang): Re_tau 550 deck 657 ms/step on 1 GPU, 197 ms/step on 4 GPUs of
one node (3.3x).

## Tools (`tools/pipe`, Python 3 + numpy; scipy for lineeig, matplotlib for plots)

| script | does |
|---|---|
| `initfield.py deck out.dat` | Poiseuille + perturbations in the low modes + noise in all modes |
| `interpfield.py src.dat deck out.dat [--xrepeat k]` | a field onto another grid (modes copied, linear in r), noise in the new modes; `--xrepeat k`: the source k times along the axis |
| `pipestats.py out.txt vfield*.dat --tmin T --runtime Runtime.dat` | mean and rms profiles in wall units |
| `compare_elkhoury.py stats.txt 180_Re_1.dat [plot.png]` | against El Khoury et al. (2013) data |
| `check_scalar_laminar.py run_dir` | the mean U, theta of a laminar steady run against the 1-D solve |
| `check_convvelo.py run_dir` | one convvelo sample against the field file of its time |
| `check_stcorr.py run_dir` | the stcorr lags 0 and 1 against the field files of the sample times |
| `compare_fieldfiles.py a.dat b.dat [tol]` | largest relative difference of two field files |
| `pipecheck.py diff\|energy\|bessel\|besselcheck` | field differences, energy, exact Bessel-profile decay test |
| `fieldspec.py`, `fieldgrowth.py` | energy per (radius, ix, \|m\|); growing modes between fields |
| `lineeig.py nx ny nz alpha0 htcoef Re [--scan]` | eigenvalues of one line's linear operator (spurious growing modes) |
