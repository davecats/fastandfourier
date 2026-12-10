#!/usr/bin/env python3
"""Check the pipe's convection-velocity statistics against the field files.

  check_convvelo.py rundir [--stats convvelo.0.bin] [--field 1] [--ptol 0.02]

For a run with exactly one statistics sample taken at the time of
vfield<n>.dat / sfield<n>.dat (--field n), recomputes from the field files,
independently of the code:
  conj(a) b                     (layout and component order);
  conj(a) d^k b/dr^k            (5-point polynomial fits, rows 3..ny);
  conj(a) (b c)                 (products through a large 2-D FFT);
and checks the pressure (u_cross_p of the mean mode over the mean u) against
the mean radial momentum balance dP/dr = -(r <vv>)'/r + <ww>/r, which holds up
to the substep time lag of the stored pressure (--ptol, relative to the largest
right-hand side).  Exit status 1 if anything is off.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipestats import read_field  # noqa: E402

COMP = dict(u=0, v=1, w=2, t=3)


def load_fields(rundir, n):
    d, nx, ny, nz, y, iy0, data = read_field(os.path.join(rundir, 'vfield%d.dat' % n))
    ms = np.arange(-nz, nz + 1)
    V = np.zeros((ny + 1, nx + 1, 2 * nz + 1, 4), complex)
    p = 0
    for iy in range(1, ny + 1):               # vfield: rows 1..ny
        keep = iy >= iy0[np.abs(ms)]
        nm = int(keep.sum())
        V[iy][:, keep, :3] = data[p:p + 3 * nm * (nx + 1)].reshape(nx + 1, nm, 3)
        p += 3 * nm * (nx + 1)
    spath = os.path.join(rundir, 'sfield%d.dat' % n)
    if os.path.exists(spath):
        sd = read_field(spath)[-1]
        p = 0
        for iy in range(0, ny + 1):           # sfield: rows 0..ny
            keep = iy >= iy0[np.abs(ms)]
            nm = int(keep.sum())
            V[iy][:, keep, 3] = sd[p:p + nm * (nx + 1)].reshape(nx + 1, nm)
            p += nm * (nx + 1)
    return nx, ny, nz, y, iy0, V


def load_stats(rundir, name, nx, ny, nz):
    tokens = open(os.path.join(rundir, 'convvelo.bin.fields')).read().split()
    vel = tokens[tokens.index('velocity_fields:') + 1:tokens.index('scalar_fields:')]
    sca = tokens[tokens.index('scalar_fields:') + 1:]
    names = vel + sca
    nprof = tokens.index('velocity_fields:') - tokens.index('profile_fields:') - 1
    body = np.fromfile(os.path.join(rundir, name), 'u1')[24:].view('<c16')
    nyr = ny + 3                              # rows -1..ny+1
    F = body[nprof * nyr:].reshape(len(names), nx + 1, 2 * nz + 1, nyr)
    return {nm: F[i].transpose(2, 0, 1)[1:ny + 2] for i, nm in enumerate(names)}   # rows 0..ny


def poly_deriv(f, y, ny, order, rows):
    out = np.zeros_like(f)
    for iy in rows:
        k0 = min(iy - 2, ny - 4)
        ks = np.arange(k0, k0 + 5)
        x = y[ks] - y[iy]
        A = np.vander(x, 5)                   # columns x^4 .. x^0
        c = np.linalg.solve(A, f[ks].reshape(5, -1))
        out[iy] = (c[3] if order == 1 else 2 * c[2]).reshape(f.shape[1:])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rundir')
    ap.add_argument('--stats', default='convvelo.0.bin')
    ap.add_argument('--field', type=int, default=1)
    ap.add_argument('--tol', type=float, default=1e-10)
    ap.add_argument('--ptol', type=float, default=0.02)
    a = ap.parse_args()
    nx, ny, nz, y, iy0, V = load_fields(a.rundir, a.field)
    cv = load_stats(a.rundir, a.stats, nx, ny, nz)
    scalar = np.abs(V[..., 3]).max() > 0
    bad = False

    def report(name, code, ref, tol, rows=slice(1, None)):
        nonlocal bad
        e = np.abs(code[rows] - ref[rows]).max() / max(np.abs(ref[rows]).max(), 1e-300)
        ok = e <= tol
        bad |= not ok
        print('%-16s %.3e %s' % (name, e, 'ok' if ok else 'FAIL'))

    report('u_cross_u', cv['u_cross_u'], np.conj(V[..., 0]) * V[..., 0], a.tol)
    report('w_cross_v', cv['w_cross_v'], np.conj(V[..., 2]) * V[..., 1], a.tol)
    rows = range(3, ny + 1)
    cases = [('u', 'u', 1), ('u', 'v', 1), ('v', 'w', 1), ('u', 'u', 2), ('w', 'w', 2)]
    if scalar:
        cases += [('t', 't', 2), ('t', 'v', 1), ('t', 't', 1)]
    for lhs, b, order in cases:
        name = '%s_cross_dy%s%s' % (lhs, 'y' if order == 2 else '', b)
        ref = np.conj(V[..., COMP[lhs]]) * poly_deriv(V[..., COMP[b]], y, ny, order, rows)
        report(name, cv[name], ref, 1e3 * a.tol, slice(3, None))

    # products through a large FFT (exact for the stored modes)
    ms = np.arange(-nz, nz + 1)
    Nx, Nm = 4 * (nx + 1), 4 * (2 * nz + 1)

    def phys(f):
        A = np.zeros((ny + 1, Nx, Nm), complex)
        A[:, :nx + 1, :][:, :, ms % Nm] = f
        A[:, Nx - nx:, :][:, :, (-ms) % Nm] = np.conj(f[:, nx:0:-1, :])
        return (np.fft.ifft2(A, axes=(1, 2)) * Nx * Nm).real

    def spec(g):
        return (np.fft.fft2(g, axes=(1, 2)) / (Nx * Nm))[:, :nx + 1, :][:, :, ms % Nm]

    P = {c: phys(V[..., i]) for c, i in COMP.items() if c != 't' or scalar}
    prods = [('u', 'u', 'u'), ('u', 'u', 'w'), ('v', 'u', 'v'), ('v', 'v', 'w'), ('w', 'w', 'w')]
    if scalar:
        prods += [('t', 't', 'u'), ('t', 't', 'w')]
    for lhs, r0, r1 in prods:
        name = '%s_cross_%s%s' % (lhs, r0, r1)
        ref = np.conj(V[..., COMP[lhs]]) * spec(P[r0] * P[r1])
        code = cv[name]
        # the code keeps |m| <= mmaxy(iy) of the product; compare there
        report(name, code, np.where(code != 0, ref, 0), a.tol)
    # d/dr of a product: of the product as each radius keeps it, |m| <= mmaxy(iy)
    # (the iy0 rule), as the code (and the right-hand side) has it
    keep = np.arange(ny + 1)[:, None] >= iy0[np.abs(ms)][None, :]
    name = 'u_cross_dyuv'
    ref = np.conj(V[..., 0]) * poly_deriv(spec(P['u'] * P['v']) * keep[:, None, :], y, ny, 1, rows)
    report(name, cv[name], np.where(cv[name] != 0, ref, 0), 1e3 * a.tol, slice(3, None))

    # the pressure: mean radial momentum
    U0 = V[:, 0, nz, 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        P0 = (cv['u_cross_p'][:, 0, nz] / np.conj(U0)).real
    w2 = np.where(np.arange(nx + 1) == 0, 1, 2)[None, :, None]
    vv = (np.abs(V[..., 1])**2 * w2).sum(axis=(1, 2))
    ww = (np.abs(V[..., 2])**2 * w2).sum(axis=(1, 2))
    lhs_, rhs_ = [], []
    for iy in range(3, ny - 2):
        ks = np.arange(iy - 2, iy + 3)
        x = y[ks] - y[iy]
        lhs_.append(np.polyfit(x, P0[ks], 4)[-2])
        rhs_.append(-np.polyfit(x, y[ks] * vv[ks], 4)[-2] / y[iy] + ww[iy] / y[iy])
    lhs_, rhs_ = np.array(lhs_), np.array(rhs_)
    e = np.abs(lhs_ - rhs_).max() / np.abs(rhs_).max()
    ok = e <= a.ptol
    bad |= not ok
    print('%-16s %.3e %s (dP/dr against -(r<vv>)\'/r + <ww>/r)' % ('pressure', e, 'ok' if ok else 'FAIL'))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
