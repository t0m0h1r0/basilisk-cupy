"""#145 B 7527526771 / A 7527606203 sec. 5 (the user's instruction 91 3: CCD vs CD, the cost of reaching the same
error line): the CD arm's three 1-D periodic operators, each a real circulant n x n matrix (h = 1/n) -- the same
objects and the same orientation as prototypes/g1/ccd_stagger (delta_vc, iota_c) and advect_steady.ccd_d2:

  delta_vc  the staggered 4th-order Pade difference, vertex -> centre:
            (1/24) d_{j-1} + (22/24) d_j + (1/24) d_{j+1} = (f_{j+1} - f_j) / h   (centre j = x_{j+1/2})
            symbol n (e^{i theta} - 1) 24 / (22 + 2 cos theta); |symbol| h = 2 sin(theta/2) / (1 - sin^2(theta/2)/6),
            the gate's reference "CD:staggered-pade4".
  iota_c    the 4th-order compact midpoint interpolation, vertex -> centre:
            (1/6) i_{j-1} + i_j + (1/6) i_{j+1} = (2/3)(f_j + f_{j+1})
            symbol (2/3)(1 + e^{i theta}) / (1 + cos(theta)/3); |symbol| = (4/3) cos(theta/2) / (1 + cos(theta)/3), the
            gate's reference "CD:staggered-interp4" (added with this file).
  d2        the 4th-order Pade second derivative:
            (1/10) s_{j-1} + s_j + (1/10) s_{j+1} = (6/5)(f_{j+1} - 2 f_j + f_{j-1}) / h^2
            symbol -n^2 12 (1 - cos theta) / (5 + cos theta), the gate's reference "CD:pade2-4".

D's check of the names and formulas (#145 D 7527647957): all three scalar compact differences (Pade type) = CD, 4th
order. The other pieces follow as in the CCD arm: delta_cv = -delta_vc^T, iota_v = iota_c^T.
This file holds only these builders: its SHA-256 is pinned in the gate's table (a change needs C / E approval).
"""

from __future__ import annotations

import numpy as np


def _circulant(sym):
    """The real circulant matrix of a symbol (numpy FFT order; the response to exp(i theta j) is sym)."""
    n = sym.size
    c = np.fft.ifft(sym)
    if np.abs(c.imag).max() > 1e-9 * max(1.0, np.abs(c.real).max()):
        raise ValueError("the symbol is not the symbol of a real operator")
    a = np.arange(n)
    return c.real[(a[:, None] - a[None, :]) % n]


def _theta(n):
    return 2 * np.pi * np.fft.fftfreq(n)


def delta_vc(n):
    """The staggered 4th-order Pade difference, vertex -> centre (n x n, h = 1/n)."""
    th = _theta(n)
    return _circulant(n * (np.exp(1j * th) - 1.0) * 24.0 / (22.0 + 2.0 * np.cos(th)))


def iota_c(n):
    """The 4th-order compact midpoint interpolation, vertex -> centre (n x n)."""
    th = _theta(n)
    return _circulant((2.0 / 3.0) * (1.0 + np.exp(1j * th)) / (1.0 + np.cos(th) / 3.0))


def d2(n):
    """The 4th-order Pade second derivative (n x n, h = 1/n)."""
    th = _theta(n)
    return _circulant(-(n * n) * 12.0 * (1.0 - np.cos(th)) / (5.0 + np.cos(th)))
