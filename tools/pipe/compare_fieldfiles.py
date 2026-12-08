#!/usr/bin/env python3
"""Largest difference of two pipe field files of the same grid (vfield or
sfield), relative to the largest value of the first; exit 1 above tol.

  compare_fieldfiles.py a.dat b.dat [tol]
"""
import re
import sys

import numpy as np

a = np.fromfile(sys.argv[1], np.uint8)
b = np.fromfile(sys.argv[2], np.uint8)
tol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-12
if len(a) != len(b):
    print(f'{sys.argv[1]}, {sys.argv[2]}: sizes differ ({len(a)}, {len(b)})')
    sys.exit(1)
# the data after the header, y(0:ny) and iy0(0:nz)
head = a[:1024].tobytes().decode('ascii', 'replace')
ny = int(re.search(r'ny=(\d+)', head).group(1))
nz = int(re.search(r'nz=(\d+)', head).group(1))
off = 1024 + 8 * (ny + 1) + 4 * (nz + 1)
if a[:off].tobytes() != b[:off].tobytes():
    print('headers or grids differ')
ca = np.frombuffer(a[off:].tobytes(), np.complex128)
cb = np.frombuffer(b[off:].tobytes(), np.complex128)
d = np.max(np.abs(ca - cb)) / np.max(np.abs(ca))
print(f'{sys.argv[2]} vs {sys.argv[1]}: max rel diff {d:.3e}')
sys.exit(0 if d <= tol else 1)
