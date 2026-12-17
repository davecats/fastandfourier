#!/usr/bin/env python3
"""Check the pipe's space-time correlation (convvelo_stcorr) against the field files.

  check_stcorr.py rundir [--stats stcorr.0.bin] [--fields 1 2]

For a run whose stcorr samples were taken exactly at the times of the given field files
(vfield<n>.dat / sfield<n>.dat, consecutive samples), recomputes from the field files,
independently of the code, at every plane and component:
  lag 0:  the mean over the samples of sum_m |f(kx, m)|^2,
  lag j:  the mean over the pairs of sum_m conj(f(t)) f(t + j stcorr_dt),
with the plane mean (kx, m) = (0, 0) excluded, and the pair counts.  Exit status 1 if
anything is off.
"""
import argparse
import os
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, '..', '..', 'postpro'))
from check_convvelo import load_fields  # noqa: E402
import stcorr  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rundir')
    ap.add_argument('--stats', default='stcorr.0.bin')
    ap.add_argument('--fields', type=int, nargs='+', default=[1, 2])
    ap.add_argument('--tol', type=float, default=1e-12)
    a = ap.parse_args()
    sc = stcorr.read(os.path.join(a.rundir, a.stats))
    F = []
    for n in a.fields:
        nx, ny, nz, y, iy0, V = load_fields(a.rundir, n)
        V[:, 0, nz, :] = 0                      # the plane mean is excluded
        F.append(V)
    ns = len(F)
    bad = False
    want = np.array([ns - j for j in range(sc.n_pairs.size)]).clip(0)
    if not np.array_equal(sc.n_pairs, want):
        print('n_pairs', sc.n_pairs[:ns + 1], 'expected', want[:ns + 1], 'FAIL')
        bad = True
    if not np.allclose(sc.y, y[sc.plane_iy], rtol=0, atol=1e-14):
        print('plane radii FAIL')
        bad = True
    for p, iy in enumerate(sc.plane_iy):
        for c in range(sc.S.shape[1]):
            for j in range(ns):
                ref = sum((np.conj(F[k][iy, :, :, c]) * F[k + j][iy, :, :, c]).sum(axis=1)
                          for k in range(ns - j)) / (ns - j)
                code = sc.S[p, c, j]
                scale = max(np.abs(ref).max(), np.abs(sum(np.abs(F[k][iy, :, :, c])**2 for k in range(ns))).max(),
                            1e-300)
                e = np.abs(code - ref).max() / scale
                ok = e <= a.tol
                bad |= not ok
                print('iy %3d  comp %d  lag %d  %.3e %s' % (iy, c, j, e, 'ok' if ok else 'FAIL'))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
