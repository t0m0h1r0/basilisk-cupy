"""#319 V-3 (design/319 17.2): the VOF of the fixed-MAC two-phase prototype with the 2-D geometric (PLIC)
reconstruction. Everything else of V-2's transport (direction-split sweeps alternating every step, the Weymouth-Yue
correction with the phase c > 1/2 at the start of the step, the mass flux M = rho1 F_phase + rho2 (F_all - F_phase),
the momentum flux form on the dual volumes with the donor value and the correction at the start of the step, the
records of the margin and W) is V-2's (prototypes.mac_v2.transport.Transport); only the phase volume through a face
changes: the swept slab of the upwind cell cut by that cell's PLIC line (MYC normal, the library's
interface.fractions.reconstruction, interface.geometry.rectangle_fraction -- the same expression as the library's
vof.h sweep).
"""

from __future__ import annotations

import numpy as np

from basilisk_cupy.interface.fractions import reconstruction
from basilisk_cupy.interface.geometry import rectangle_fraction
from prototypes.mac_v2.transport import Transport


def _pad(a, periodic_y):
    a = np.pad(a, ((1, 1), (0, 0)), mode="wrap")                      # x: periodic (V-2's grids)
    return np.pad(a, ((0, 0), (1, 1)), mode="wrap" if periodic_y else "edge")


def plic(g, f):
    """(nx, ny, alpha) per cell (zero in full / empty cells), from f with one ghost layer."""
    return reconstruction(_pad(np.clip(f, 0.0, 1.0), not g.walls))


def plic_phase_flux(g, f, vel, dt, axis, rec=None):
    """The volume of the f = 1 phase through the faces of direction ``axis`` (0: x faces (n, n), 1: y faces) in dt."""
    h = g.h
    n = g.n
    nx, ny, al = rec if rec is not None else plic(g, f)
    fc = np.clip(f, 0.0, 1.0)
    if axis == 0:
        prev = lambda a: np.roll(a, 1, 0)                              # noqa: E731  the cell i - 1 of face i
        cur = lambda a: a                                              # noqa: E731
        nn, nt = nx, ny
    else:
        if g.walls:
            def prev(a):
                out = np.zeros((n, n + 1))
                out[:, 1:] = a
                return out

            def cur(a):
                out = np.zeros((n, n + 1))
                out[:, :-1] = a
                return out
        else:
            prev = lambda a: np.roll(a, 1, 1)                          # noqa: E731
            cur = lambda a: a                                          # noqa: E731
        nn, nt = ny, nx
    un = vel * dt / h
    s = np.where(un > 0.0, 1.0, -1.0)

    def upwind(a):
        return np.where(s > 0.0, prev(a), cur(a))
    cu = upwind(fc)
    a_n, a_t, a_al = upwind(nn), upwind(nt), upwind(al)
    bx = s * un - 0.5
    frac = rectangle_fraction(-s * a_n, a_t, a_al, -0.5, -0.5, bx, 0.5)
    cf = np.where((cu <= 0.0) | (cu >= 1.0), cu, frac)
    phi = cf * vel * dt * h
    if axis == 1 and g.walls:
        phi[:, 0] = phi[:, -1] = 0.0
    return phi


class Transport3(Transport):
    """V-2's transport with the PLIC phase flux (design/319 17.2)."""

    def _phase_flux(self, d, f, vel, dt):
        return plic_phase_flux(self.g, f, vel, dt, 0 if d == "x" else 1)
