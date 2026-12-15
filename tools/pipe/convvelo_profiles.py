#!/usr/bin/env python3
"""Mean and second-moment profiles of the pipe from its convvelo chunks.

  convvelo_profiles.py run_dir out.npz [--fields vfield1.dat]

Per chunk convvelo.<i>.bin of run_dir (averaging window t0..t1 in its header):
the mean profiles U, Theta (component_means) and, summed over all (ix, m) of
the cross-correlations (ix >= 1 twice), the plane- and time-averaged second
moments <uu>, <vv>, <ww>, <uv>, <tt>, <ut>, <vt> minus the products of the
means.  The radial grid comes from a field file of the run.  Only the fields
needed are read (memory map).  Also, from Runtime.dat over each window: the
mean wall shear -dU/dr, theta_w, theta_b, and the sample count.

Units of the run (R = 1, velocity 2 U_b with meanflowx = 0.25).
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipestats import read_field  # noqa: E402

WANT = ['u_cross_u', 'v_cross_v', 'w_cross_w', 'u_cross_v', 't_cross_t', 't_cross_u', 't_cross_v']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rundir')
    ap.add_argument('out')
    ap.add_argument('--fields', default=None)
    a = ap.parse_args()
    fpath = a.fields or sorted(glob.glob(os.path.join(a.rundir, 'vfield*.dat')))[0]
    _, nx, ny, nz, y, _, _ = read_field(fpath)
    tok = open(os.path.join(a.rundir, 'convvelo.bin.fields')).read().split()
    vel = tok[tok.index('velocity_fields:') + 1:tok.index('scalar_fields:')]
    names = vel + tok[tok.index('scalar_fields:') + 1:]
    nprof = tok.index('velocity_fields:') - tok.index('profile_fields:') - 1
    nyr = ny + 3
    fsize = nyr * (2 * nz + 1) * (nx + 1)
    # runs without the scalar list mean_t and the scalar fields in convvelo.bin.fields but do not write them:
    # take the layout from the size of a chunk
    c0 = sorted(glob.glob(os.path.join(a.rundir, 'convvelo.[0-9]*.bin')))[0]
    ntot = (os.path.getsize(c0) - 24) // 16
    if (ntot - nprof * nyr) % fsize != 0 or (ntot - nprof * nyr) // fsize != len(names):
        nprof, names = nprof - 1, vel
        assert ntot == nprof * nyr + len(names) * fsize, 'convvelo layout not recognised'
    w = np.where(np.arange(nx + 1) == 0, 1.0, 2.0)[:, None, None]    # [ix, m, iy]
    rt = np.loadtxt(os.path.join(a.rundir, 'Runtime.dat'))
    chunks = sorted(glob.glob(os.path.join(a.rundir, 'convvelo.[0-9]*.bin')),
                    key=lambda p: int(re.findall(r'convvelo\.(\d+)\.bin', p)[0]))
    res = dict(r=y, t0=[], t1=[], nsamp=[], U=[], T=[], shear=[], thw=[], thb=[], nrt=[])
    want = [k for k in WANT if k in names]      # runs without the scalar have no t_cross_*
    scalar = rt.shape[1] > 8
    for k in want:
        res[k] = []
    for p in chunks:
        with open(p, 'rb') as f:
            t0, t1 = np.frombuffer(f.read(16), '<f8')
            ns = int(np.frombuffer(f.read(8), '<i8')[0])
        mm = np.memmap(p, '<c16', 'r', offset=24)
        prof = np.array(mm[:nprof * nyr]).reshape(nprof, nyr)[:, 1:ny + 2]     # rows 0..ny
        U = prof[0].real
        T = prof[3].real if nprof > 3 else np.zeros_like(U)
        res['t0'].append(t0); res['t1'].append(t1); res['nsamp'].append(ns)
        res['U'].append(U); res['T'].append(T)
        mean = dict(u=U, v=np.zeros_like(U), w=prof[2].real, t=T)
        for k in want:
            i = names.index(k)
            F = np.array(mm[nprof * nyr + i * fsize:nprof * nyr + (i + 1) * fsize]).reshape(nx + 1, 2 * nz + 1, nyr)
            tot = (w * F).sum(axis=(0, 1)).real[1:ny + 2]
            a_, b_ = k.split('_cross_')
            res[k].append(tot - mean[a_] * mean[b_])
        sel = (rt[:, 0] > t0 - 1e-9) & (rt[:, 0] <= t1 + 1e-9)
        res['shear'].append(rt[sel, 1].mean())
        res['thw'].append(rt[sel, 7].mean() if scalar else np.nan)
        res['thb'].append(rt[sel, 8].mean() if scalar else np.nan); res['nrt'].append(int(sel.sum()))
        print('%s: t %.1f..%.1f, %d samples, shear %.4f' % (os.path.basename(p), t0, t1, ns, res['shear'][-1]))
    np.savez(a.out, **{k: np.array(v) for k, v in res.items()})


if __name__ == '__main__':
    main()
