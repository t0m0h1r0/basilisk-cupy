"""監修：45°・N = 32・mean・位置 0.0137・A-1 のみで育つ成分が、どこにあるか（t = 8 の速度と、A-1 が変えるポテンシャルのセル）。
  PYTHONPATH=. python audit/e2/where.py"""
import warnings

import numpy as np

from basilisk_cupy.time import basilisk_centered as bcm
from cases.r0_178_e2 import hydro, position_closed
from basilisk_cupy.interface.heights import position

warnings.filterwarnings("ignore")
LAST = {}
orig = bcm.CenteredNS.step


def step(self, *a, **k):
    LAST["ns"] = self
    return orig(self, *a, **k)


bcm.CenteredNS.step = step
from basilisk_cupy.interface import two_phase

orig_init = two_phase.TwoPhase.__init__


def init(self, *a, **k):
    orig_init(self, *a, **k)
    LAST["tp"] = self


two_phase.TwoPhase.__init__ = init
n = 32
hydro(45.0, 0.0137, n=n, t_end=8.0, a1=True, b1=False, kind="mean", samples=(8.0,))
ns, tp = LAST["ns"], LAST["tp"]
u = np.hypot(np.asarray(ns.u[0].interior), np.asarray(ns.u[1].interior))
i, j = np.unravel_index(np.argmax(u), u.shape)
print("max |u| %.2e at cell (%d, %d) of %d; distance to the nearest wall (cells): %d" % (u.max(), i, j, n, min(i, j, n - 1 - i, n - 1 - j)))
for d in (0, 2, 4, 8):
    m = np.zeros_like(u, bool)
    m[d:n - d, d:n - d] = True
    print("  max |u| at distance >= %d from the walls: %.2e" % (d, u[m].max()))
f = tp.f.interior
G = (0.0, 0.0)
xp = np
a = position_closed(f, tp.f.bc, tp.f.grid, (np.sin(np.pi / 4), np.cos(np.pi / 4)), (0.5, 0.5137))
b = position(f, tp.f.bc, tp.f.grid, (np.sin(np.pi / 4), np.cos(np.pi / 4)), (0.5, 0.5137))
diff = np.argwhere((np.abs(a - b) > 1e-12) & ((a < 1e29) | (b < 1e29)))
print("cells whose position differs between A-1 and the library at t = 8:", [tuple(map(int, c)) for c in diff][:20])
