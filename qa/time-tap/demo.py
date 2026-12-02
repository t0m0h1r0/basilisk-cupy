"""E's feasibility demo of the time-tap test (design page qa/time-tap/DESIGN.md): taps at the creation points of each
time level, spies at the stage functions' inputs, the response matrix (bitwise), against the design graph."""
import sys
sys.path.insert(0, ".")   # run from the repository root
import numpy as np
from cases.r0_shear import MU, RHO
from prototypes.mac_v3.s1v3 import S1V3
from prototypes.mac_v3.surface import tension_force
from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3
from prototypes.mac_v3.grid3 import Grid3
from prototypes.mac_v3 import y0
n = 16
g = TwoPhaseGridV3(n, "periodic", rho=RHO, mu=MU, shear="area"); gf = Grid3(n, True, True, rho=RHO)
f0 = y0.initial_fraction(n, "drop")
x = (np.arange(n) + 0.5) / n
u0 = 0.5 + 0.1 * np.sin(2 * np.pi * x)[:, None] * np.ones((1, n)); v0 = 0.3 + 0.1 * np.cos(2 * np.pi * x)[None, :] * np.ones((n, 1))
u0, v0 = g.zeros()[0] + 0.5, g.zeros()[1] + 0.3
rng = np.random.default_rng(3)
u0 = u0 + 0.05 * rng.standard_normal(u0.shape); v0 = v0 + 0.05 * rng.standard_normal(v0.shape)
mixed = (f0 > 1e-6) & (f0 < 1 - 1e-6)
SIG = {"f": rng.standard_normal(f0.shape) * mixed, "u": rng.standard_normal(u0.shape), "v": rng.standard_normal(v0.shape)}
DELTA = 1e-7

def run(tap=None, mutant=None):
    """One S1V3 step; returns the recorded stage-call inputs (copies). tap = (point): perturb that object at its creation."""
    rec = {}
    I = S1V3(g, force_ff=lambda t, ff, fo: tension_force(gf, ff, 1.0, "hf", 1.0 / 0.2, f_old=(None if mutant == "no_fold" else fo)) if mutant != "force_fn_only" else tension_force(gf, (fo if fo is not None else ff), 1.0, "hf", 1.0 / 0.2), tol=1e-10, uref=1.0)
    calls = {"solve": 0}
    o_solve, o_T = I.S.solve, I.T.step
    def solve(ru, rv, f, tau, fu=None, fv=None, **kw):
        calls["solve"] += 1; k = ("P", "C1", "C2")[calls["solve"] - 1]
        fz = (lambda a: None if a is None else a.copy())
        if mutant == "c1_old_f" and k in ("C1", "C2"): f = f0_in[0]
        rec[k] = {"ru": ru.copy(), "rv": rv.copy(), "f": f.copy(), "fu": fz(fu), "fv": fz(fv)}
        U, V, p = o_solve(ru, rv, f, tau, fu, fv, **kw)
        if tap == "Uh" and k == "P": U, V = U + DELTA * SIG["u"], V + DELTA * SIG["v"]
        if tap == "U1" and k == "C1": U, V = U + DELTA * SIG["u"], V + DELTA * SIG["v"]
        return U, V, p
    def Tstep(f, u, v, Uh, Vh, dt):
        rec["T"] = {"f": f.copy(), "u": u.copy(), "v": v.copy(), "Uh": Uh.copy(), "Vh": Vh.copy()}
        f1, us, vs = o_T(f, u, v, Uh, Vh, dt)
        if tap == "f1": f1 = f1 + DELTA * SIG["f"]
        if tap == "us": us, vs = us + DELTA * SIG["u"], vs + DELTA * SIG["v"]
        return f1, us, vs
    I.S.solve, I.T.step = solve, Tstep
    f_in, u_in, v_in = f0.copy(), u0.copy(), v0.copy()
    f0_in = [f_in]
    if tap == "f0": f_in = f_in + DELTA * SIG["f"]
    if tap == "u0": u_in, v_in = u_in + DELTA * SIG["u"], v_in + DELTA * SIG["v"]
    I.step(f_in, u_in, v_in, 0.0, 0.01)
    return rec
base = run()
taps = ["f0", "u0", "Uh", "f1", "us", "U1"]
slots = [(s, a) for s in ("P", "T", "C1", "C2") for a in (("ru", "rv", "f", "fu", "fv") if s != "T" else ("f", "u", "v", "Uh", "Vh"))]
def matrix(mutant=None):
    b = run(mutant=mutant) if mutant else base
    M = {}
    for tp in taps:
        r = run(tp, mutant)
        M[tp] = {}
        for s, a in slots:
            x, y = b[s][a], r[s][a]
            M[tp][s + "." + a] = "·" if (x is None and y is None) else ("1" if not np.array_equal(x, y) else "0")
    return M
def show(M, title):
    print("==", title)
    cols = [s + "." + a for s, a in slots]
    print("%-4s " % "tap" + " ".join("%-6s" % c for c in cols))
    for tp in taps: print("%-4s " % tp + " ".join("%-6s" % M[tp][c] for c in cols))
M = matrix(); show(M, "design code (1 = the slot changed bitwise)")
M2 = matrix("c1_old_f"); show(M2, "mutant: C1/C2 solve given f^n")
M3 = matrix("no_fold"); show(M3, "mutant: force ignores f_old")
M4 = matrix("force_fn_only"); show(M4, "mutant: corrections' force from f^n only (stage-1 timing)")
diff = lambda A, B: [(tp, c) for tp in taps for c in A[tp] if A[tp][c] != B[tp][c]]
print("mutant c1_old_f differs from design at:", diff(M, M2))
print("mutant no_fold differs from design at:", diff(M, M3))
print("mutant force_fn_only differs from design at:", diff(M, M4))

# ---- L1: one argument at a time, bitwise (the force of the corrections: tension_force(f, f_old))
def l1(mutant=None):
    f1 = y0.initial_fraction(n, "drop"); f1 = 0.7 * f1 + 0.3 * np.roll(np.roll(f1, 1, 0), 1, 1)      # a different level from f0
    force = lambda ff, fo: tension_force(gf, ff, 1.0, "hf", 1.0 / 0.2, f_old=(None if mutant == "no_fold" else fo))
    b = force(f1, f0); out = {}
    for name, (ff, fo) in {"f": (f1 + DELTA * SIG["f"], f0), "f_old": (f1, f0 + DELTA * SIG["f"])}.items():
        r = force(ff, fo); out[name] = "1" if not (np.array_equal(b[0], r[0]) and np.array_equal(b[1], r[1])) else "0"
    return out
print("L1 design   (force of the corrections; 1 = output changed):", l1())
print("L1 no_fold  (force ignores f_old)                         :", l1("no_fold"))
