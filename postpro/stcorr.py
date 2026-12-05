"""Reader and estimators for the space-time correlation files ``stcorr.<i>.bin``.

The solver (``src/channel/io/convvelo_stcorr.f90``) writes, per averaging window, the
streamwise spectrum of the space-time correlation at zero spanwise separation,

    S(kx, tau) = sum_kz < conj(f(kx, kz, t)) f(kx, kz, t + tau) >,

on a few wall-parallel planes, for every component (u, v, w, scalars), on a set
of lags.  From it

    R(xi, tau) = S(0, tau) + 2 Re sum_{kx > 0} S(kx, tau) exp(i kx xi)

is the correlation of the fluctuation about the plane mean, at any xi -- the
grid in xi is the reader's choice, there is none in the data.

Convection velocity, after Quadrio & Luchini (2003) and Kim & Hussain (1993):
at each lag, xi_max(tau) = argmax_xi R(xi, tau), and U_c(tau) = xi_max/tau.
``peak_velocity`` finds xi_max by Newton iteration on dR/dxi = 0, started from a
fine scan, so it is free of grid quantisation; ``grid_peak_velocity`` instead
takes the maximum over a given xi grid (optionally with a three-point parabolic
refinement), which is what a correlation computed on a DNS grid gives.
"""

from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass

import numpy as np

MAGIC = b"STCORR01"


@dataclass
class StCorr:
    nx: int
    ny: int
    nz: int
    n_phi: int
    alfa0: float
    beta0: float
    nu: float              # kinematic viscosity, 1/Re in the code's units
    dt_sample: float
    t0: float
    t1: float
    plane_iy: np.ndarray   # (n_planes,)
    y: np.ndarray          # (n_planes,)
    n_pairs: np.ndarray    # (n_lags,)
    lag: np.ndarray        # (n_lags,) mean lag of the pairs
    lag_min: np.ndarray
    lag_max: np.ndarray
    S: np.ndarray          # (n_planes, n_comp, n_lags, nx+1) complex

    @property
    def kx(self) -> np.ndarray:
        return self.alfa0 * np.arange(self.nx + 1)

    @property
    def lx(self) -> float:
        return 2.0 * np.pi / self.alfa0

    def component_names(self) -> list[str]:
        return ["u", "v", "w"] + [f"t{i + 1}" for i in range(self.n_phi)]


def read(path: str) -> StCorr:
    with open(path, "rb") as fh:
        if fh.read(8) != MAGIC:
            raise ValueError(f"{path}: not a stcorr file")
        nx, ny, nz, n_planes, n_comp, n_lags, n_phi = np.fromfile(fh, "<i4", 7)
        alfa0, beta0, nu, dt_sample, t0, t1 = np.fromfile(fh, "<f8", 6)
        plane_iy = np.fromfile(fh, "<i4", n_planes)
        y = np.fromfile(fh, "<f8", n_planes)
        n_pairs = np.fromfile(fh, "<i8", n_lags)
        lag = np.fromfile(fh, "<f8", n_lags)
        lag_min = np.fromfile(fh, "<f8", n_lags)
        lag_max = np.fromfile(fh, "<f8", n_lags)
        count = (nx + 1) * n_lags * n_comp * n_planes
        S = np.fromfile(fh, "<c16", count)
        if S.size != count:
            raise ValueError(f"{path}: truncated")
        # Fortran order (kx, lag, comp, plane) -> (plane, comp, lag, kx)
        S = S.reshape((n_planes, n_comp, n_lags, nx + 1))
    return StCorr(int(nx), int(ny), int(nz), int(n_phi), alfa0, beta0, nu, dt_sample, t0, t1,
                  plane_iy, y, n_pairs, lag, lag_min, lag_max, S)


def _index(path: str) -> int:
    m = re.search(r"stcorr\.(\d+)\.bin$", path)
    return int(m.group(1)) if m else -1


def read_case(case_dir: str, first: int = 0) -> StCorr:
    """All windows of a case, from index ``first`` on, combined by their pair counts."""
    files = sorted(glob.glob(os.path.join(case_dir, "stcorr.*.bin")), key=_index)
    files = [f for f in files if _index(f) >= first]
    if not files:
        raise FileNotFoundError(f"no stcorr.*.bin in {case_dir}")
    parts = [read(f) for f in files]
    out = parts[0]
    w = np.array([p.n_pairs for p in parts], dtype=float)          # (n_win, n_lags)
    wsum = w.sum(axis=0)
    safe = np.where(wsum > 0, wsum, 1.0)
    S = sum(p.S * p.n_pairs[None, None, :, None] for p in parts) / safe[None, None, :, None]
    lag = sum(p.lag * p.n_pairs for p in parts) / safe
    return StCorr(out.nx, out.ny, out.nz, out.n_phi, out.alfa0, out.beta0, out.nu, out.dt_sample,
                  min(p.t0 for p in parts), max(p.t1 for p in parts), out.plane_iy, out.y,
                  wsum.astype(np.int64), lag,
                  np.min([p.lag_min for p in parts], axis=0), np.max([p.lag_max for p in parts], axis=0), S)


def correlation(S_lag: np.ndarray, kx: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """R(xi) for one lag, from S(kx >= 0); not normalised."""
    phase = np.exp(1j * np.outer(xi, kx))                          # (n_xi, n_kx)
    return S_lag[0].real + 2.0 * (phase[:, 1:] @ S_lag[1:]).real


def _dR(S_lag, kx, xi):
    e = np.exp(1j * kx[1:] * xi) * S_lag[1:]
    d1 = 2.0 * np.sum(1j * kx[1:] * e).real
    d2 = 2.0 * np.sum(-(kx[1:] ** 2) * e).real
    return d1, d2


def peak_position(S_lag: np.ndarray, kx: np.ndarray, guess: float, half_width: float,
                  n_scan: int = 401, tol: float = 1e-10) -> float:
    """xi of the maximum of R near ``guess``: a scan over guess +- half_width, then Newton."""
    xi = guess + np.linspace(-half_width, half_width, n_scan)
    x = xi[np.argmax(correlation(S_lag, kx, xi))]
    for _ in range(50):
        d1, d2 = _dR(S_lag, kx, x)
        if d2 >= 0:          # not a maximum: keep the scan value
            break
        step = -d1 / d2
        x += step
        if abs(step) < tol * max(1.0, abs(x)):
            break
    return x


def peak_velocity(sc: StCorr, plane: int, comp: int, lags=None, c_guess: float | None = None):
    """U_c(tau) = xi_max(tau)/tau for every lag > 0 (no grid quantisation).

    Returns (tau, U_c, R_max) with R_max = R(xi_max, tau)/R(0, 0).
    """
    kx = sc.kx
    S = sc.S[plane, comp]
    if lags is None:   # every lag that has pairs (a short run fills only the first ones)
        lags = np.arange(1, S.shape[0])[sc.n_pairs[1:] > 0]
    lags = np.asarray(lags)
    r00 = correlation(S[0], kx, np.array([0.0]))[0]
    tau = sc.lag[lags]
    # The slope at the smallest lag seeds the guess for the others.
    if c_guess is None:
        c_guess = peak_position(S[lags[0]], kx, 0.0, 0.25 * sc.lx) / tau[0]
    uc, rmax = np.empty(len(lags)), np.empty(len(lags))
    for n, j in enumerate(lags):
        x = peak_position(S[j], kx, c_guess * tau[n], 0.5 * sc.lx / 2)
        uc[n] = x / tau[n]
        rmax[n] = correlation(S[j], kx, np.array([x]))[0] / r00
    return tau, uc, rmax


def grid_peak_velocity(sc: StCorr, plane: int, comp: int, lag_index: int, dx: float,
                       c_guess: float, parabolic: bool = False) -> float:
    """U_c from the maximum of R on the grid xi = m*dx, as a DNS-grid correlation gives it."""
    kx = sc.kx
    S = sc.S[plane, comp, lag_index]
    tau = sc.lag[lag_index]
    m0 = int(round(c_guess * tau / dx))
    m = np.arange(m0 - 20, m0 + 21)
    R = correlation(S, kx, m * dx)
    i = int(np.argmax(R))
    x = m[i] * dx
    if parabolic and 0 < i < len(m) - 1:
        a, b, c = R[i - 1], R[i], R[i + 1]
        x += 0.5 * dx * (a - c) / (a - 2 * b + c)
    return x / tau


def map_rxt(sc: StCorr, plane: int, comp: int, xi: np.ndarray) -> np.ndarray:
    """R(xi, tau)/R(0, 0) on the given xi for every lag: (n_lags, n_xi)."""
    kx = sc.kx
    S = sc.S[plane, comp]
    r00 = correlation(S[0], kx, np.array([0.0]))[0]
    return np.array([correlation(S[j], kx, xi) for j in range(S.shape[0])]) / r00
