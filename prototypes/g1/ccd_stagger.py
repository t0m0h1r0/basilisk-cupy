"""#145 F (B 7459396278 の順：定常の運ぶ場の本の前に、補間 ι の門の行): the two 1-D staggered operators of D's #518
79.1 / 79.5 (design/checks/482_115_time_energy.py ``sym1d``), built from the library's periodic CCD -- each returned
as a real circulant n x n matrix (h = 1/n), the object the run uses and the gate probes (prototypes/opclass TABLE):

  delta_vc  the staggered difference D0 T6, vertex -> centre: symbol (e^{i theta} - 1) n T6(theta),
            T6 = 15/8 - (7/16) kappa1 cot(theta/2) - kappa2/32 (#566's periodic T6; D's #518 75.2). The gate reads it
            as "CCD から導いた作用素:staggered-T6" (the reference already in the gate).
  iota_c    the staggered interpolation, vertex -> centre: the library's FCCD 6th-order face interpolation
            (basilisk_cupy/discretization/ccd.py ``interp_f``: (u_l + u_r)/2 + (5h/32)(p_l - p_r) + (h^2/64)(q_l + q_r),
            p = f', q = f'' of one coupled CCD solve): symbol (1 + e^{i theta})(1/2 - kappa2/64) + (5/32) i kappa1
            (1 - e^{i theta}) = e^{i theta/2} [cos(theta/2)(1 - kappa2/32) + (5/16) kappa1 sin(theta/2)]. The gate reads
            it as "CCD から導いた作用素:staggered-iota6" (the reference added with this file).

kappa1 = h Im d1, kappa2 = -h^2 Re d2 with d1, d2 the symbols of the library's CCD D1, D2 (ccd_matrices(n, h, periodic,
periodic): one coupled f' / f'' solve; both outputs are used). The other pieces of #518 79.1 follow from these two:
delta_cv = -delta_vc^T, iota_v = iota_c^T.
The library's ccd_matrices is called directly here (the gate probes THIS module's functions, one operator per record).
This file holds only these builders: its SHA-256 is pinned in the gate's table (a change needs C / E approval).
"""

from __future__ import annotations

import numpy as np


def ccd_kappas(n):
    """(theta, kappa1, kappa2) of the library's periodic CCD on n points (h = 1/n), numpy FFT order."""
    from basilisk_cupy.discretization import ccd
    h = 1.0 / n
    D1, D2 = ccd.ccd_matrices(n, h, "periodic", "periodic")[:2]
    D1 = np.asarray(D1.todense() if hasattr(D1, "todense") else D1)
    D2 = np.asarray(D2.todense() if hasattr(D2, "todense") else D2)
    th = 2 * np.pi * np.fft.fftfreq(n)
    return th, h * np.fft.fft(D1[:, 0]).imag, -(h * h) * np.fft.fft(D2[:, 0]).real


def _circulant(sym):
    """The real circulant matrix of a symbol (numpy FFT order; the response to exp(i theta j) is sym)."""
    n = sym.size
    c = np.fft.ifft(sym)
    if np.abs(c.imag).max() > 1e-9 * max(1.0, np.abs(c.real).max()):
        raise ValueError("the symbol is not the symbol of a real operator")
    a = np.arange(n)
    return c.real[(a[:, None] - a[None, :]) % n]


def t6_symbol(n):
    th, k1, k2 = ccd_kappas(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        t6 = 15.0 / 8.0 - (7.0 / 16.0) * k1 * np.cos(th / 2) / np.sin(th / 2) - k2 / 32.0
    return np.where(th != 0, t6, 1.0)


def delta_vc(n):
    """D0 T6, vertex -> centre (n x n, h = 1/n)."""
    th = 2 * np.pi * np.fft.fftfreq(n)
    return _circulant((np.exp(1j * th) - 1.0) * n * t6_symbol(n))


def iota_c(n):
    """The FCCD 6th-order interpolation, vertex -> centre (n x n)."""
    th, k1, k2 = ccd_kappas(n)
    e = np.exp(1j * th)
    return _circulant((1.0 + e) * (0.5 - k2 / 64.0) + (5.0 / 32.0) * (1j * k1) * (1.0 - e))
