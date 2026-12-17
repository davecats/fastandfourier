#!/usr/bin/env python3
"""Laminar fully developed pipe flow with the active scalar against a 1-D solve.

  check_scalar_laminar.py RUN_DIR [--tol 1e-4]

RUN_DIR holds cyl.in and the last vfield<n>.dat / sfield<n>.dat of a run
that has reached its steady state.  The mean axial velocity U(r) and the mean
scalar T(r) of the files are compared with the solution of

  ni (r U')'/r + ri T + G = 0,  U(1) = 0,  integral(U r dr) = meanflowx,
  kappa (r T')'/r = gamma U - c      (tbc=flux:  T'(1) = qw, T(1) as the run's;
                                     c = dT/dt, the run's uniform drift: its
                                     discrete wall flux and sink differ slightly)
  kappa (r T')'/r = -Q               (tbc=temperature: T(1) = tw, 2 int(T r dr) = tb)

(G the mean pressure gradient, Q the uniform source; both are unknowns), by
second-order finite differences on a fine uniform grid.  Prints the largest
differences relative to max |U| and max |T - T(1)|; exit status 1 above tol.
"""
import argparse
import glob
import re
import sys

import numpy as np

HEADER = 1024


def read_deck(path):
    d = {}
    for line in open(path):
        for k, v in re.findall(r'(\w+)\s*=\s*([^\s]*)', line):
            d[k] = v
    return d


def read_mean(path, ncomp, nx, ny, nz, first_row):
    """The mean mode (ix = 0, m = 0) of every component, rows first_row..ny."""
    with open(path, 'rb') as f:
        f.seek(HEADER)
        y = np.fromfile(f, np.float64, ny + 1)
        iy0 = np.fromfile(f, np.int32, nz + 1)
        data = np.fromfile(f, np.complex128)
    m = np.arange(-nz, nz + 1)
    out = np.zeros((ny + 1, ncomp))
    pos = 0
    for iy in range(first_row, ny + 1):
        present = iy >= iy0[np.abs(m)]
        for ix in range(nx + 1):
            for k, mm in enumerate(m[present]):
                if ix == 0 and mm == 0:
                    out[iy] = data[pos:pos + ncomp].real
                pos += ncomp
    return y, out


def reference(d, tw_run, n=4000):
    """U, T on r = 0..1 (n intervals): rows of the linear system, least squares
    (with tbc=flux the T equations hold only up to their compatibility and the
    level T(1) = tw_run is one more row)."""
    ni = 1.0 / float(d['Re'])
    kappa = ni / float(d['Pr'])
    ri = float(d.get('ri', 0))
    flux = d.get('tbc', 'flux') == 'flux'
    mf = float(d['meanflowx'])
    r = np.linspace(0, 1, n + 1)
    h = 1.0 / n
    nu = n + 1
    iG, iQ = 2 * nu, 2 * nu + 1
    rows, rhs = [], []

    def new_row():
        rows.append(np.zeros(2 * nu + 2))
        rhs.append(0.0)
        return rows[-1]

    def lap(a, off, i, c):
        # c (r f')'/r at r_i into row a, f at columns off..off+n
        if i == 0:
            a[off] += -4 * c / h**2
            a[off + 1] += 4 * c / h**2
            return
        rp, rm = r[i] + h / 2, r[i] - h / 2
        a[off + i - 1] += c * rm / (r[i] * h**2)
        a[off + i] += -c * (rp + rm) / (r[i] * h**2)
        if i < n:
            a[off + i + 1] += c * rp / (r[i] * h**2)
        else:
            # ghost f(n+1) = f(n-1) + 2 h f'(1), f'(1) = qw (the T row at the wall)
            a[off + i - 1] += c * rp / (r[i] * h**2)
            rhs[-1] -= c * rp / (r[i] * h**2) * 2 * h * float(d['qw'])
    for i in range(n):
        a = new_row()
        lap(a, 0, i, ni)
        a[nu + i] += ri
        a[iG] = 1
    a = new_row()
    a[n] = 1
    for i in range(n + 1):
        a = new_row()
        if not flux and i == n:
            a[nu + n] = 1
            rhs[-1] = float(d['tw'])
            continue
        lap(a, nu, i, kappa)
        if flux:
            a[i] -= kappa * float(d['qw']) / mf          # - gamma U
        a[iQ] = 1        # temperature: the source Q; flux: -c, the run's uniform drift
    w = np.full(nu, h) * r
    w[-1] *= 0.5
    a = new_row()
    a[:nu] = w
    rhs[-1] = mf
    a = new_row()
    if flux:
        a[nu + n] = 1
        rhs[-1] = tw_run
    else:
        a[nu:2 * nu] = 2 * w
        rhs[-1] = float(d.get('tb', 0))
    sol = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    return r, sol[:nu], sol[nu:2 * nu], sol[iQ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--tol', type=float, default=1e-4)
    a = ap.parse_args()
    d = read_deck(a.run + '/cyl.in')
    nx, ny, nz = int(d['nx']), int(d['ny']), int(d['nz'])
    num = lambda p: int(re.search(r'(\d+)\.dat$', p).group(1))
    vf = max(glob.glob(a.run + '/vfield*.dat'), key=num)
    sf = a.run + '/s' + vf.split('/')[-1][1:]
    y, vel = read_mean(vf, 3, nx, ny, nz, 1)
    _, th = read_mean(sf, 1, nx, ny, nz, 0)
    U, T = vel[:, 0], th[:, 0]
    r, Ur, Tr, q = reference(d, T[ny])
    U0 = np.interp(y, r, Ur)
    T0 = np.interp(y, r, Tr)
    # row 0 of U is not stored in vfield: skip it
    eu = np.max(np.abs(U[1:] - U0[1:])) / np.max(np.abs(Ur))
    et = np.max(np.abs(T - T0)) / np.max(np.abs(Tr - Tr[-1]))
    print(f'{vf}: U max rel diff {eu:.3e}, T max rel diff {et:.3e} '
          f'(source/drift {q:.3e}; U(0) ref {Ur[0]:.6f} run {U[1]:.6f} at r={y[1]:.4f}; T(0) ref {Tr[0]:.6f} run {T[0]:.6f})')
    sys.exit(0 if max(eu, et) < a.tol else 1)


if __name__ == '__main__':
    main()
