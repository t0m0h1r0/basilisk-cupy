"""The manufactured flows of design/319 10.3a on the MAC faces (prototype, outside the library).

  mix  (C1, K1, K2, K3): periodic, cases.r0p1_unsteady_viscous.mix (two waves, boost U = (1, 0.37), pressure 0)
  box  (D1, D2, K1, ..., K4): no-slip box, cases.r0_box_exact (E-6: psi = sin^2(pi x) sin^2(pi y) A(t), OMEGA = 3)
  tg   (C4): Taylor-Green carried by the boost, exp(-8 pi^2 nu t) (an exact Navier-Stokes solution; nu = 0 in V-1)
  lid  (B1, B2): the lid-driven box of #233, lid speed 16 x^2 (1 - x)^2 (no corner singularity), at rest at t = 0;
       the grid must be built with Grid(n, False, lid=lid_profile(n))

Face values of the velocity from the stream function at the nodes, u = (psi(x_i, y_{j+1}) - psi(x_i, y_j)) / h
(the face average of psi_y), v = -(psi(x_{i+1}, y_j) - psi(x_i, y_j)) / h: discretely divergence free (D U = 0
exactly). The body force: the point value at the face centre (A's choice, recorded).
"""

from __future__ import annotations

import math

import numpy as np

BOOST = (1.0, 0.37)
PI = math.pi


def _psi_mix(nu):
    from cases.r0p1_unsteady_viscous import mix

    fpsi, _, _, fax, fay = mix(nu, BOOST)
    return fpsi, fax, fay


def _psi_box():
    from cases import r0_box_exact as B

    def psi(x, y, t):
        A, _ = B._A(t)
        return np.sin(PI * x) ** 2 * np.sin(PI * y) ** 2 * A + 0.0 * x
    return psi, B.force


def lid_profile(n):
    x = np.arange(n + 1) / n
    return 16 * x ** 2 * (1 - x) ** 2


class Flow:
    def __init__(self, name, grid, nu):
        self.name, self.g, self.nu = name, grid, nu
        n, h = grid.n, grid.h
        nodes = np.arange(n + 1) * h
        self.X, self.Y = np.meshgrid(nodes, nodes, indexing="ij")
        (self.Xu, self.Yu), (self.Xv, self.Yv) = grid.face_positions()
        if name == "mix":
            self.psi, fax, fay = _psi_mix(nu)
            self._force = lambda t: (fax(self.Xu, self.Yu, t) + 0.0 * self.Xu, fay(self.Xv, self.Yv, t) + 0.0 * self.Xv)
            self.boost = BOOST
        elif name == "tg":                                             # C4: Taylor-Green, nu = 0, carried by U
            def psi(x, y, t):
                X, Y = x - BOOST[0] * t, y - BOOST[1] * t
                return np.sin(2 * PI * X) * np.sin(2 * PI * Y) / (2 * PI) * math.exp(-8 * PI ** 2 * nu * t)
            self.psi = psi
            self._force = lambda t: (0.0 * self.Xu, 0.0 * self.Xv)
            self.boost = BOOST
        elif name == "lid":                                            # B1: lid 16 x^2 (1 - x)^2 (#233), at rest
            self.psi = lambda x, y, t: 0.0 * x
            lu, lv = grid.lid_rhs()
            self._force = lambda t: (nu * lu, nu * lv)
            self.boost = (0.0, 0.0)
        elif name in ("box7", "box7f"):                            # design/319 15: E-7 (point / face-average force)
            from cases import r0_box_e7 as E7

            self.psi = lambda x, y, t: E7.psi(x, y, t)
            if name == "box7":
                self._force = lambda t: (E7.force(self.Xu, self.Yu, t, nu)[0], E7.force(self.Xv, self.Yv, t, nu)[1])
            else:
                self._force = lambda t: E7.force_face_avg(grid.n, t, nu)
            self.boost = (0.0, 0.0)
        elif name == "box":
            self.psi, force = _psi_box()
            self._force = lambda t: (force(self.Xu, self.Yu, t, nu)[0], force(self.Xv, self.Yv, t, nu)[1])
            self.boost = (0.0, 0.0)
        else:
            raise ValueError(name)

    def velocity(self, t, scale=1.0):
        """The exact face values at time t (discretely divergence free). ``scale``: the stream function multiplied by
        one number (design/319 11.11: the rounding floor, 1 +- 2^-50; the boost is not scaled)."""
        g, h = self.g, self.g.h
        P = (self.psi(self.X, self.Y, t) + 0.0 * self.X) * scale            # (n + 1, n + 1) node values
        u = (P[:, 1:] - P[:, :-1]) / h + self.boost[0]                      # (n + 1, n)
        v = -(P[1:, :] - P[:-1, :]) / h + self.boost[1]                     # (n, n + 1)
        if g.periodic:
            return u[:-1, :].copy(), v[:, :-1].copy()
        u[0, :] = u[-1, :] = 0.0
        v[:, 0] = v[:, -1] = 0.0
        return u, v

    def force(self, t):
        fu, fv = self._force(t)
        fu, fv = np.array(fu, dtype=float), np.array(fv, dtype=float)
        if not self.g.periodic:
            fu[0, :] = fu[-1, :] = 0.0
            fv[:, 0] = fv[:, -1] = 0.0
        return fu, fv

    def speed_ref(self):
        u, v = self.velocity(0.0)
        return float(max(np.abs(u).max(), np.abs(v).max()))
