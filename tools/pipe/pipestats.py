#!/usr/bin/env python3
"""Mean and RMS profiles of the pipe from dns-pipe field files.

  pipestats.py out.txt vfield*.dat [--tmin T] [--runtime Runtime.dat]

Per field: the mean axial velocity U(r) = u(ix=0, m=0) and the covariances of
(u, v, w) summed over the stored modes as dns-pipe's velocity_variance.m
(2 x ix >= 1, plus ix = 0 without m = 0). The time average uses the fields with
time >= tmin. u_tau from the time-averaged wall shear of Runtime.dat (column 2,
-dU/dr at the wall, averaged over t >= tmin) if given, else from the averaged
U(r) by a one-sided 3-point difference. Writes columns
  y+  r  U+  urms+  vrms+  wrms+  uv+  Re(u conj v)  Im(u conj v)
Prints Re_tau, U_b, U_c.

With the active scalar (sfield<n>.dat next to each vfield<n>.dat, read when
present): theta_w, the mixing-cup theta_b, Nu = 2 q_w/(theta_w - theta_b)
(q_w the mean wall gradient), theta_tau = kappa q_w/u_tau (kappa = 1/(Re Pr),
--pr, default the deck value in ./cyl.in), and the columns
  (theta_w - Theta)/theta_tau  theta_rms/theta_tau  <u theta>/(u_tau theta_tau)
  <v theta>/(u_tau theta_tau)  Theta  theta_rms  <u theta>  <v theta>
after the velocity's (u, v the axial and radial components, fluctuations).
"""
import argparse
import re

import numpy as np

HEADER = 1024


def read_field(path):
    with open(path, 'rb') as f:
        head = f.read(HEADER).decode(errors='ignore')
        d = dict(re.findall(r'(\w+)\s*=\s*([^\s]*)', head))
        nx, ny, nz = int(d['nx']), int(d['ny']), int(d['nz'])
        y = np.frombuffer(f.read(8 * (ny + 1)), '<f8')
        iy0 = np.frombuffer(f.read(4 * (nz + 1)), '<i4')
        data = np.frombuffer(f.read(), '<c16')
    return d, nx, ny, nz, y, iy0, data


def field_moments(path):
    d, nx, ny, nz, y, iy0, data = read_field(path)
    m = np.abs(np.arange(-nz, nz + 1))
    U = np.zeros(ny + 1)
    C = np.zeros((ny + 1, 3, 3), complex)
    p = 0
    for iy in range(1, ny + 1):
        keep = iy >= iy0[m]
        nm = int(keep.sum())
        blk = data[p:p + 3 * nm * (nx + 1)].reshape(nx + 1, nm, 3)
        p += 3 * nm * (nx + 1)
        mm = np.arange(-nz, nz + 1)[keep]
        zero = np.flatnonzero(mm == 0)[0]
        U[iy] = blk[0, zero, 0].real
        w = np.full((nx + 1, nm), 2.0)
        w[0, :] = 1.0
        w[0, zero] = 0.0
        C[iy] = np.einsum('xm,xmi,xmj->ij', w, blk, blk.conj())
    return float(d.get('time', 'nan')), y, U, C, float(d['Re'])


def scalar_moments(vpath):
    """Theta(r), and per radius <theta theta>, <u theta>, <v theta> of the
    fluctuations and <U theta> of the whole field (mixing cup), from the
    sfield next to vpath (None if there is none)."""
    import os
    spath = os.path.join(os.path.dirname(vpath), 's' + os.path.basename(vpath)[1:])
    if not os.path.basename(vpath).startswith('v') or not os.path.exists(spath):
        return None
    d, nx, ny, nz, y, iy0, data = read_field(spath)
    _, _, _, _, _, _, vdata = read_field(vpath)
    m = np.abs(np.arange(-nz, nz + 1))
    T = np.zeros(ny + 1)
    S = np.zeros((ny + 1, 4))
    p = 0
    q = 0
    for iy in range(0, ny + 1):
        keep = iy >= iy0[m]
        nm = int(keep.sum())
        th = data[p:p + nm * (nx + 1)].reshape(nx + 1, nm)
        p += nm * (nx + 1)
        if iy == 0:
            vel = np.zeros((nx + 1, nm, 3), complex)
        else:
            vel = vdata[q:q + 3 * nm * (nx + 1)].reshape(nx + 1, nm, 3)
            q += 3 * nm * (nx + 1)
        mm = np.arange(-nz, nz + 1)[keep]
        zero = np.flatnonzero(mm == 0)[0]
        T[iy] = th[0, zero].real
        w = np.full((nx + 1, nm), 2.0)
        w[0, :] = 1.0
        S[iy, 3] = np.sum(w * (vel[:, :, 0] * th.conj()).real)      # <u theta>, mean mode included
        w[0, zero] = 0.0
        S[iy, 0] = np.sum(w * np.abs(th)**2)
        S[iy, 1] = np.sum(w * (vel[:, :, 0] * th.conj()).real)
        S[iy, 2] = np.sum(w * (vel[:, :, 1] * th.conj()).real)
    return T, S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('fields', nargs='+')
    ap.add_argument('--tmin', type=float, default=0.0)
    ap.add_argument('--runtime')
    ap.add_argument('--pr', type=float, help='Prandtl number (default: Pr of ./cyl.in)')
    a = ap.parse_args()
    n = 0
    ns = 0
    for fn in a.fields:
        t, y, U, C, Re = field_moments(fn)
        if t < a.tmin:
            continue
        if n == 0:
            Us, Cs = np.zeros_like(U), np.zeros_like(C)
            Ts, Ss = np.zeros_like(U), np.zeros((len(U), 4))
            t0 = t
        Us += U
        Cs += C
        sm = scalar_moments(fn)
        if sm is not None:
            Ts += sm[0]
            Ss += sm[1]
            ns += 1
        n += 1
        t1 = t
    U, C = Us / n, Cs / n
    if ns not in (0, n):
        raise SystemExit('sfield files exist for only %d of %d fields' % (ns, n))
    # covariance of the fluctuations: the mean mode is excluded from C
    if a.runtime:
        rt = np.loadtxt(a.runtime)
        sel = rt[:, 0] >= a.tmin
        shear = abs(rt[sel, 1].mean())
    else:
        h1, h2 = y[-1] - y[-2], y[-1] - y[-3]
        # one-sided derivative at the wall from U(ny), U(ny-1), U(ny-2)
        c1 = -h2 / (h1 * (h2 - h1))
        c2 = h1 / (h2 * (h2 - h1))
        c0 = -(c1 + c2)
        shear = abs(c0 * U[-1] + c1 * U[-2] + c2 * U[-3])
    nu = 1.0 / Re
    ut = np.sqrt(nu * shear)
    retau = ut / nu * y[-1]
    # bulk velocity 2 int U r dr (radius 1), trapezoid
    ub = 2 * np.trapezoid(U * y, y) if hasattr(np, 'trapezoid') else 2 * np.trapz(U * y, y)
    print('fields %d  t %.1f .. %.1f  Re_tau %.2f  u_tau %.5f  U_b %.5f  U_c %.5f  U_c/U_b %.4f'
          % (n, t0, t1, retau, ut, ub, U[0] if U[0] else U[1], (U[0] if U[0] else U[1]) / ub, ))
    yp = (y[-1] - y) * retau / y[-1]
    rms = np.sqrt(np.maximum(np.real(np.stack([C[:, 0, 0], C[:, 1, 1], C[:, 2, 2]], 1)), 0)) / ut
    head = '# Re_tau %.4f u_tau %.6f U_b %.6f fields %d t %.2f..%.2f' % (retau, ut, ub, n, t0, t1)
    cols = '# y+ r U+ urms+ vrms+ wrms+ uv+ Re(uv*) Im(uv*)'
    extra = None
    if ns:
        T, S = Ts / n, Ss / n
        pr = a.pr
        if pr is None:
            pr = float(re.search(r'\bPr\s*=\s*([^\s]+)', open('cyl.in').read()).group(1))
        kappa = 1.0 / (Re * pr)
        h1, h2 = y[-1] - y[-2], y[-1] - y[-3]
        c1 = -h2 / (h1 * (h2 - h1))
        c2 = h1 / (h2 * (h2 - h1))
        c0 = -(c1 + c2)
        qw = c0 * T[-1] + c1 * T[-2] + c2 * T[-3]
        trap = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
        tb = trap(S[:, 3] * y, y) / trap(U * y, y)
        nu_n = 2 * qw / (T[-1] - tb)
        tt = kappa * qw / ut
        print('theta_w %.6f  theta_b %.6f  q_w %.6f  Nu %.4f  theta_tau %.6f  Pr %g'
              % (T[-1], tb, qw, nu_n, tt, pr))
        head += ' theta_w %.6f theta_b %.6f q_w %.6f Nu %.5f theta_tau %.6f Pr %g' % (T[-1], tb, qw, nu_n, tt, pr)
        cols += ' (Tw-T)+ trms+ ut+ vt+ T trms ut vt'
        trms = np.sqrt(np.maximum(S[:, 0], 0))
        extra = np.stack([(T[-1] - T) / tt, trms / tt, S[:, 1] / (ut * tt), S[:, 2] / (ut * tt),
                          T, trms, S[:, 1], S[:, 2]], 1)
    with open(a.out, 'w') as f:
        f.write(head + '\n')
        f.write(cols + '\n')
        for i in range(1, len(y)):
            row = [yp[i], y[i], U[i] / ut, rms[i, 0], rms[i, 1], rms[i, 2],
                   C[i, 0, 1].real / ut**2, C[i, 0, 1].real, C[i, 0, 1].imag]
            if extra is not None:
                row += list(extra[i])
            f.write(' '.join('%.6e' % v for v in row) + '\n')


if __name__ == '__main__':
    main()
