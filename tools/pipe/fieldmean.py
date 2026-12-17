#!/usr/bin/env python3
"""Time mean of the axially uniform modes (ix = 0, all m) of a run's field files.

  fieldmean.py run_dir out.npz [--tmin T]

Averages vfield<n>.dat (u, v, w) and sfield<n>.dat (theta) with time >= tmin
(header 'time').  The ix = 0 modes give the mean flow U(r, phi) and Theta(r, phi)
of a case whose mean is not axisymmetric (qshape=halfsine), e.g.
U(r, phi) = Re sum_m V[iy, m + nz, 0] exp(i m phi).  Saves y, nz, times and the
averaged modes V (ny+1, 2nz+1, 3) and S (ny+1, 2nz+1); rows without a mode are 0.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipestats import read_field  # noqa: E402


def ix0_modes(path, ncomp, first_row):
    d, nx, ny, nz, y, iy0, data = read_field(path)
    m = np.arange(-nz, nz + 1)
    out = np.zeros((ny + 1, 2 * nz + 1, ncomp), complex)
    p = 0
    for iy in range(first_row, ny + 1):
        keep = iy >= iy0[np.abs(m)]
        nm = int(keep.sum())
        blk = data[p:p + ncomp * nm * (nx + 1)].reshape(nx + 1, nm, ncomp)
        p += ncomp * nm * (nx + 1)
        out[iy, m[keep] + nz] = blk[0]
    return float(d.get('time', 'nan')), y, nz, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rundir')
    ap.add_argument('out')
    ap.add_argument('--tmin', type=float, default=0.0)
    a = ap.parse_args()
    num = lambda p: int(re.search(r'(\d+)\.dat$', p).group(1))
    V = S = None; times = []
    for vf in sorted(glob.glob(a.rundir + '/vfield*.dat'), key=num):
        sf = os.path.join(a.rundir, 's' + os.path.basename(vf)[1:])
        t, y, nz, v = ix0_modes(vf, 3, 1)
        if t < a.tmin or not os.path.exists(sf):
            continue
        _, _, _, s = ix0_modes(sf, 1, 0)
        V = v if V is None else V + v
        S = s[:, :, 0] if S is None else S + s[:, :, 0]
        times.append(t)
    n = len(times)
    np.savez(a.out, y=y, nz=nz, times=np.array(times), V=V / n, S=S / n)
    print(f'{a.rundir}: {n} fields, t {times[0]:.1f} .. {times[-1]:.1f}')


if __name__ == '__main__':
    main()
