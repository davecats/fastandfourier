#!/usr/bin/env python3
"""Laminar pipe flow with the half-sine wall flux (qshape=halfsine) against its Fourier series.

  check_scalar_halfsine.py RUN_DIR [--tol 1e-4]

RUN_DIR holds cyl.in and the last sfield<n>.dat of a run with an axially
uniform (laminar) velocity that has reached its steady state.  The flux is
qw pi sin(phi) on 0 < phi < pi, 0 elsewhere, with the coefficients

  c_0 = 1,  c_{+-1} = -+ i pi/4,  c_m = -1/(m^2 - 1) (m even),  0 (m odd, |m| > 1).

Only the mean mode feels the sink -gamma u, so the others solve Laplace's equation
with d theta_m/dr (1) = qw c_m: theta_m(r) = qw c_m r^|m|/|m|.  Compared are the
modes ix = 0, 0 < |m| <= nz of the field on all its rows, relative to the largest
|theta_1| (exit status 1 above tol), and the wall temperature theta(1, phi) - mean.
"""
import argparse
import glob
import re
import sys

import numpy as np

from check_scalar_laminar import HEADER, read_deck


def coef(m):
    if m == 0:
        return 1.0
    if abs(m) == 1:
        return -1j * np.sign(m) * np.pi / 4
    return -1.0 / (m * m - 1) if m % 2 == 0 else 0.0


def read_modes(path, nx, ny, nz):
    """theta(iy, m) of ix = 0 (nan where the row does not hold the mode)."""
    with open(path, 'rb') as f:
        f.seek(HEADER)
        y = np.fromfile(f, np.float64, ny + 1)
        iy0 = np.fromfile(f, np.int32, nz + 1)
        data = np.fromfile(f, np.complex128)
    m = np.arange(-nz, nz + 1)
    out = np.full((ny + 1, 2 * nz + 1), np.nan, complex)
    pos = 0
    for iy in range(ny + 1):
        present = m[iy >= iy0[np.abs(m)]]
        out[iy, present + nz] = data[pos:pos + len(present)]
        pos += len(present) * (nx + 1)
    return y, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--tol', type=float, default=1e-4)
    a = ap.parse_args()
    d = read_deck(a.run + '/cyl.in')
    nx, ny, nz, qw = int(d['nx']), int(d['ny']), int(d['nz']), float(d['qw'])
    num = lambda p: int(re.search(r'(\d+)\.dat$', p).group(1))
    sf = max(glob.glob(a.run + '/sfield*.dat'), key=num)
    y, th = read_modes(sf, nx, ny, nz)
    ref = np.zeros_like(th)
    for k, m in enumerate(range(-nz, nz + 1)):
        if m != 0:
            ref[:, k] = qw * coef(m) * y**abs(m) / abs(m)
    sel = np.ones(2 * nz + 1, bool); sel[nz] = False
    diff = np.where(np.isnan(th), 0, th - ref)[:, sel]
    scale = np.max(np.abs(ref[:, nz + 1]))
    e = np.max(np.abs(diff)) / scale
    worst = np.unravel_index(np.argmax(np.abs(diff)), diff.shape)
    mw = np.arange(-nz, nz + 1)[sel][worst[1]]
    phi = np.linspace(0, 2 * np.pi, 9)[:-1]
    m = np.arange(-nz, nz + 1)
    tw = lambda c: np.real(np.exp(1j * np.outer(phi, m[sel])) @ c[sel])
    print(f'{sf}: modes max rel diff {e:.3e} (at m={mw}, r={y[worst[0]]:.4f}); '
          f'wall theta - mean at phi = 0, pi/4, ..: run {np.round(tw(th[ny]), 5)} ref {np.round(tw(ref[ny]), 5)}')
    sys.exit(0 if e < a.tol else 1)


if __name__ == '__main__':
    main()
