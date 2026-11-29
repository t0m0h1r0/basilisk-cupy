"""#178 / PR #265（ユーザーの指示その 4 の 3）：界面の面の力 a = alpha(f) phi_face(f) (f_r - f_l)/h で、ポテンシャルから t = 0 の
phi0 を引くと、線形化が変わるか。ライブラリの TwoPhase._interfacial_force を使い、f0 のまわりの方向微分（中心差分）を比べる。
  J_orig df = d/de a(f0 + e df; phi(f0 + e df)),  J_sub df = d/de a(f0 + e df; phi(f0 + e df) - phi0)
差は B'(f0) df phi0（B = alpha grad f）のはず。45度、N = 32、位置 0.0137（修正の前の形の phi0 は 6.3e-4）。
  PYTHONPATH=. python audit/e2lin/linearize.py"""
import warnings

import numpy as np

from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
from basilisk_cupy.boundary import Neumann
from basilisk_cupy.interface.heights import NODATA, position
from basilisk_cupy.interface.two_phase import TwoPhase
from basilisk_cupy.time.basilisk_centered import CenteredNS
from cases.r0_178_e2 import decision_copy, plane_fraction, position_closed

warnings.filterwarnings("ignore")
N, TH, OFF = 32, 45.0, 0.0137
h = 1.0 / N
th = np.radians(TH)
G = (-np.sin(th), -np.cos(th))
Z = (0.5, 0.5 + OFF)


def build(form):
    grid = CartesianGrid((N, N))
    ns = CenteredNS(grid, uf_normal={w: 0.0 for w in ("left", "right", "bottom", "top")}, tolerance=1e-10)
    bc = BoundaryConditions()
    for ax in (0, 1):
        for side in (0, 1):
            bc.set((ax, side), Neumann(0.0))
    f0 = np.asarray(plane_fraction(grid, TH, OFF))
    tp = TwoPhase(ns, CellField.from_interior(grid, f0.copy(), bc), rho1=1.0, rho2=1e-3)
    G1 = ((tp.rho2 - tp.rho1) * G[0], (tp.rho2 - tp.rho1) * G[1])

    def pot(t):
        f = t.f.interior
        if form == "library":
            return position(f, t.f.bc, t.f.grid, G1, Z)
        return position_closed(decision_copy(f, np), t.f.bc, t.f.grid, G1, Z)

    return grid, ns, tp, f0, pot


def accel(ns, tp, f, pot):
    tp.f.interior = f
    tp.f.fill_ghosts()
    ns._run_hooks("properties")
    tp.potentials = [pot]
    for ax in range(2):
        ns.a[ax] = np.zeros_like(np.asarray(ns.alpha[ax]))
    tp._interfacial_force(ns)
    return np.concatenate([np.asarray(ns.a[ax]).ravel() for ax in range(2)])


for form in ("library", "a1b1"):
    grid, ns, tp, f0, pot = build(form)
    phi0 = np.asarray(pot(tp))
    d0 = phi0 < NODATA / 2

    def sub(t, pot=pot, phi0=phi0, d0=d0):
        p = np.asarray(pot(t))
        both = (p < NODATA / 2) & d0
        return np.where(both, p - phi0, p)

    mixed = (f0 > 1e-6) & (f0 < 1 - 1e-6)
    rng = np.random.default_rng(0)
    res = []
    for trial in range(5):
        df = np.where(mixed, rng.random(f0.shape) - 0.5, 0.0)
        e = 1e-7
        J = []
        for p in (pot, sub):
            J.append((accel(ns, tp, f0 + e * df, p) - accel(ns, tp, f0 - e * df, p)) / (2 * e))
        same_set = all(np.array_equal(np.asarray(pot(tp)) < NODATA / 2, d0) for _ in (0,))
        res.append((np.abs(J[0] - J[1]).max() / np.abs(J[0]).max(), np.linalg.norm(J[0] - J[1]) / np.linalg.norm(J[0]),
                    np.abs(J[0]).max(), np.abs(J[0] - J[1]).max(), same_set))
    base_force = np.abs(accel(ns, tp, f0, pot)).max()
    print("%-8s max|phi0| %.2e, force at the base state max %.2e | relative difference of J (5 random df): max-norm %s, "
          "2-norm %s | max|J| %.2e, max|J - J_sub| %.2e | interfacial set unchanged: %s" %
          (form, np.abs(phi0[d0]).max(), base_force, " ".join("%.1e" % r[0] for r in res),
           " ".join("%.1e" % r[1] for r in res), res[0][2], res[0][3], all(r[4] for r in res)))
# domain switch: a pure cell next to the interface made mixed by 1e-10 (a mass-preserving interface perturbation would do this)
grid, ns, tp, f0, pot = build("library")
phi0 = np.asarray(pot(tp))
f1 = f0.copy()
pure = np.argwhere((f0 == 0.0))
cands = [(i, j) for i, j in pure if any(0 <= i + a < N and 0 <= j + b < N and 0 < f0[i + a, j + b] < 1 for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)))]
i, j = cands[len(cands) // 2]
f1[i, j] = 1e-10
tp.f.interior = f1
tp.f.fill_ghosts()
p1 = np.asarray(pot(tp))
new = (p1 < NODATA / 2) & ~(phi0 < NODATA / 2)
print("domain switch: cell (%d, %d) f = 0 -> 1e-10: cells newly defined %d, their potential (not subtracted) %.3g" %
      (i, j, int(new.sum()), float(np.abs(p1[new]).max()) if new.any() else 0.0))
# the jump of the force across the switch (both forms), and the size of the dropped term against amplitude
for form in ("library", "a1b1"):
    grid, ns, tp, f0, pot = build(form)
    phi0 = np.asarray(pot(tp))
    d0 = phi0 < NODATA / 2

    def sub(t, pot=pot, phi0=phi0, d0=d0):
        p = np.asarray(pot(t))
        both = (p < NODATA / 2) & d0
        return np.where(both, p - phi0, p)

    for amp in (1e-6, 1e-10, 1e-13):
        f1 = f0.copy()
        f1[i, j] = amp
        out = []
        for p in (pot, sub):
            a0 = accel(ns, tp, f0, p)
            out.append(np.abs(accel(ns, tp, f1, p) - a0).max())
        print("switch %-8s f(%d,%d) = %.0e: max change of the face acceleration, original %.3e, subtracted %.3e" %
              (form, i, j, amp, out[0], out[1]))
# P1 of design/178 11.2 (A-1 without the extrapolation, B-1), and the check that the difference is B'(f0) df phi0
from cases.r0_178_e2 import heights_closed
from cases.r0_178_t import _contact_only

for form in ("library", "a1-noext", "a1b1"):
    grid, ns, tp, f0, pot = build("library" if form == "library" else "a1b1")
    if form == "a1-noext":
        G1 = ((tp.rho2 - tp.rho1) * G[0], (tp.rho2 - tp.rho1) * G[1])

        def pot(t, G1=G1):
            c = decision_copy(t.f.interior, np)
            return position(c, t.f.bc, t.f.grid, G1, Z, hs=_contact_only(c, t.f.bc, heights_closed(c, t.f.bc), np))
    phi0 = np.asarray(pot(tp)).copy()
    d0 = phi0 < NODATA / 2

    def sub(t, pot=pot, phi0=phi0, d0=d0):
        p = np.asarray(pot(t))
        return np.where((p < NODATA / 2) & d0, p - phi0, p)

    df = np.where((f0 > 1e-6) & (f0 < 1 - 1e-6), np.random.default_rng(1).random(f0.shape) - 0.5, 0.0)
    e = 1e-7
    der = lambda p: (accel(ns, tp, f0 + e * df, p) - accel(ns, tp, f0 - e * df, p)) / (2 * e)
    Jo, Js, Jb = der(pot), der(sub), der(lambda t, c=phi0: c)
    print("%-8s max|phi0| %.2e, |J - J_sub|/|J| (2-norm) %.2e, |J - J_sub - B' df phi0| max %.1e (|J - J_sub| max %.1e)" %
          (form, np.abs(phi0[d0]).max(), np.linalg.norm(Jo - Js) / np.linalg.norm(Jo), np.abs(Jo - Js - Jb).max(),
           np.abs(Jo - Js).max()))
