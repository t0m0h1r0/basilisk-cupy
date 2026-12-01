"""#319 V-3 (design/319 17.2, PR #409 (D), F's direction of 2026-12-01 (the user's directive 17, 3)): the node
viscosity for oblique interfaces. The cell viscosity stays V-2's (arithmetic in f). The node (i h, j h) takes the
harmonic mean with theta = the phase-1 area fraction of the h x h control volume centred on the node: the four
quarter cells around it, each cut by its own cell's PLIC line (rectangle_fraction), summed; a full / empty cell
contributes its f. Next to a wall (V-2's y walls) only the two inner quarters (theta = their mean). At a layer
(0 degrees) this is V-2's "harmonic_line" value (PR #409's model; checked by Y0-7).
"""

from __future__ import annotations

import numpy as np

from basilisk_cupy.interface.geometry import rectangle_fraction
from prototypes.mac_v2.tp import TwoPhaseGrid
from prototypes.mac_v3.transport3 import plic

# the node is at the corner of each of its four cells; the quarter rectangle in that cell's unit coordinates
_QUARTERS = {(0, 0): (-0.5, -0.5, 0.0, 0.0),        # the cell (i, j): the node at its lower-left corner
             (-1, 0): (0.0, -0.5, 0.5, 0.0),        # the cell (i - 1, j): lower-right
             (0, -1): (-0.5, 0.0, 0.0, 0.5),        # the cell (i, j - 1): upper-left
             (-1, -1): (0.0, 0.0, 0.5, 0.5)}        # the cell (i - 1, j - 1): upper-right


def quarter_fractions(g, f):
    """{offset: (n, n) array}: the phase-1 fraction of each cell's quarter at its corner (cells indexed by the cell)."""
    nx, ny, al = plic(g, f)
    fc = np.clip(f, 0.0, 1.0)
    full = (fc <= 0.0) | (fc >= 1.0)
    out = {}
    for off, (ax, ay, bx, by) in _QUARTERS.items():
        q = rectangle_fraction(nx, ny, al, ax, ay, bx, by)
        out[off] = np.where(full, fc, q)
    return out


def node_theta(g, f):
    """theta at the nodes: (n, n) periodic in y or (n, n + 1) with V-2's y walls (x periodic)."""
    q = quarter_fractions(g, f)
    n = g.n
    if not g.walls:
        acc = (q[(0, 0)] + np.roll(q[(-1, 0)], 1, 0) + np.roll(q[(0, -1)], 1, 1)
               + np.roll(np.roll(q[(-1, -1)], 1, 0), 1, 1))
        return acc / 4.0
    th = np.zeros((n, n + 1))
    lower = q[(0, 0)] + np.roll(q[(-1, 0)], 1, 0)                     # the cells above the node row j (cell j)
    upper = q[(0, -1)] + np.roll(q[(-1, -1)], 1, 0)                   # the cells below (cell j - 1)
    th[:, 1:-1] = (lower[:, 1:] + upper[:, :-1]) / 4.0
    th[:, 0] = lower[:, 0] / 2.0                                       # wall nodes: the two inner quarters
    th[:, -1] = upper[:, -1] / 2.0
    return th


class TwoPhaseGridV3(TwoPhaseGrid):
    """V-2's grid with shear="area" (the node viscosity from the control-volume area fraction)."""

    def viscosities(self, f):
        if self.shear != "area":
            return super().viscosities(f)
        mc = f * self.mu1 + (1 - f) * self.mu2
        th = node_theta(self, f)
        with np.errstate(divide="ignore", invalid="ignore"):
            mn = 1.0 / (th / self.mu1 + (1 - th) / self.mu2) if self.mu1 > 0 and self.mu2 > 0 else np.zeros_like(th)
        return mc, mn
