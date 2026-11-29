"""design/240 (R0-T): first narrowing of the time-integration candidates on a small model. No solver is run.

  OMP_NUM_THREADS=1 python -u design/checks/240_stage_stokes.py        (about a minute)

Model (the one of 214_viscous_time.py): u in R^12, u' = P (B(u, u) + V u + F(t)), V = D^-1 L with a density ratio
1000 (stiff where rho is small), P the D-weighted projector on {G^T u = 0}. P and V do NOT commute (as with walls or
a density jump), B is bilinear (advection), F a time-dependent force. The projection is exact here: the collocated
approximate projection, VOF and the interfacial forces are outside this model (see the design text).

Every scheme below is an approximate solution of the STAGE PROBLEM
    U - tau (V U + grad) = r,   G^T U = 0          ("stage Stokes problem", tau = a fraction of dt)
  coupled      : solved exactly
  split(k, g0) : k passes of  u2 = (1 - tau V)^-1 (r + tau g_x), u3 = u2 - tau g_x, U = P u3, g_x <- (U - u3)/tau,
                 starting from g_x = g0 (g0 = the pressure gradient stored from the previous solve, or 0)

Schemes (one transport per step, with the half-step state: the only form compatible with a sharp VOF transport)
  c            : current scheme: no predictor (advection from u^n), backward Euler, split(1, stored g)
  d1+BE, V2-I  : the two rejected candidates (from 214_viscous_time.py)
  S1           : predictor = coupled backward Euler half step; a = B(U, U) + F(t + dt/2); corrector = SDIRK2 for
                 u' = a + V u + grad from u^n, both stages coupled.   3 stage problems per step
  S1-mid       : the same predictor; corrector = implicit midpoint (u^{n+1} = 2 U' - u^n; 2 stage problems)
  S1/k         : S1 with every stage problem replaced by split(k, stored g)
Checks: 1 order (requirement 1), 2 stiff limit (2), 3 steady fixed point (3), 4 dependence on the stored pressure
gradient (4), 5 contraction of the split iteration (cost of 'coupled').
"""
import importlib.util
import os

import numpy as np
from scipy.optimize import least_squares, root

_spec = importlib.util.spec_from_file_location("v214", os.path.join(os.path.dirname(__file__), "214_viscous_time.py"))
v214 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v214)
GAM = v214.GAM


class Stage:
    """The stage problem for one model and one scale of V."""

    def __init__(self, M, vscale):
        self.n, self.P, self.V = M["n"], M["P"], M["V"] * vscale
        self.I = np.eye(self.n)

    def coupled(self, r, tau):
        A = np.vstack([self.P @ (self.I - tau * self.V), self.I - self.P])
        U = np.linalg.lstsq(A, np.concatenate([self.P @ r, np.zeros(self.n)]), rcond=None)[0]
        g = (U - tau * (self.V @ U) - r) / tau                 # = grad (in range(1 - P))
        return U, g

    def split(self, r, tau, g0, k):
        g = g0
        for _ in range(k):
            u2 = np.linalg.solve(self.I - tau * self.V, r + tau * g)
            u3 = u2 - tau * g
            U = self.P @ u3
            g = (U - u3) / tau
        return U, g

    def solve(self, r, tau, g0, k, un=None):
        if k == "ppe":                                         # one pass, g_x from the current state (review of 8e745f2)
            gx = -(self.I - self.P) @ (self.V @ un + (r - un) / tau)
            return self.split(r, tau, gx, 1)
        return self.coupled(r, tau) if k is None else self.split(r, tau, g0, k)


def make_step(M, vscale, name, k=None, pred_scale=1.0):
    """Returns step(u, t, dt, g) -> (u_new, g_new); g is the stored pressure gradient (used only by split forms)."""
    S = Stage(M, vscale)
    B = lambda c, q: np.einsum("ijk,j,k->i", M["T"], c, q)
    F = M["F"]

    def step(u, t, dt, g):
        if name == "c":
            us = u + dt * (B(u, u) + F(t + 0.5 * dt))
            return S.split(us, dt, g, 1)
        if name in ("d1+BE", "V2-I"):
            return v214.step(M, u, t, dt, name, vscale), g
        fh = F(t + 0.5 * dt)
        U, g = S.solve(u + 0.5 * dt * (pred_scale * B(u, u) + fh), 0.5 * dt, g, k, u)   # predictor (half step)
        a = B(U, U) + fh
        if name == "S1-mid":
            Um, g = S.solve(u + 0.5 * dt * a, 0.5 * dt, g, k, u)
            return 2.0 * Um - u, g
        U1, g = S.solve(u + GAM * dt * a, GAM * dt, g, k, u)
        k1 = (U1 - u) / (GAM * dt)
        U2, g = S.solve(u + (1.0 - GAM) * dt * k1 + GAM * dt * a, GAM * dt, g, k, u)
        return U2, g

    return step


SCHEMES = (("c", "c", None), ("d1+BE", "d1+BE", None), ("V2-I", "V2-I", None), ("S1", "S1", None),
           ("S1-mid", "S1-mid", None), ("S1/1", "S1", 1), ("S1/2", "S1", 2), ("S1/4", "S1", 4), ("S1/ppe", "S1", "ppe"))


def run(M, vscale, name, k, u0, T, steps, short=None):
    step = make_step(M, vscale, name, k)
    u, g, t, dt = u0.copy(), np.zeros(M["n"]), 0.0, T / steps
    for i in range(steps):
        if short is not None and i == steps // 2:                # a very short step in the middle, then the rest
            u, g = step(u, t, short, g)
            t += short
        u, g = step(u, t, dt, g)
        t += dt
    return u, t


def order_table():
    M = v214.model()
    u0 = M["P"] @ np.random.default_rng(1).standard_normal(M["n"])
    print("1. order: global error at T = 1, steps 40 / 80 / 160 / 320 and the last ratio")
    for sc in (0.02, 2.0):
        ref = v214.reference(M, u0, 1.0, sc)
        lam = np.abs(np.linalg.eigvals(M["V"] * sc)).max()
        print("   max |lambda| of V = %.3g" % lam)
        for label, name, k in SCHEMES:
            e = [np.abs(run(M, sc, name, k, u0, 1.0, n)[0] - ref).max() for n in (40, 80, 160, 320)]
            print("      %-8s %s  ratio %.2f" % (label, " ".join("%.2e" % v for v in e), e[-2] / e[-1]))


def stiff_table(dt=0.01):
    M = v214.model()
    M0 = dict(M, T=np.zeros_like(M["T"]), F=lambda t: 0.0)
    n = M["n"]
    nP = np.linalg.norm(M["P"], 2)
    lam0 = np.abs(np.linalg.eigvals(M["V"])).max()
    scales = (1e-1, 1e1, 1e3)
    print("2. stiff limit (B = 0, F = 0, dt = %g): spectral radius / 2-norm (relative to |P|) of the step on the state"
          " (u, stored g * dt)" % dt)
    print("   max |lambda| dt:  " + "  ".join("%-16.3g" % (lam0 * s * dt) for s in scales))
    for label, name, k in SCHEMES:
        if name in ("d1+BE", "V2-I"):
            continue
        row = []
        for s in scales:
            step = make_step(M0, s, name, k)
            cols = []
            for e in np.eye(2 * n):
                u, g = step(M["P"] @ e[:n], 0.0, dt, e[n:] / dt)
                cols.append(np.concatenate([u, g * dt]))
            A = np.array(cols).T
            row.append("%.3f / %-8.3g" % (np.abs(np.linalg.eigvals(A)).max(), np.linalg.norm(A[:n, :n], 2) / nP))
        print("   %-8s          %s" % (label, "  ".join("%-16s" % r for r in row)))


def steady_table():
    """Steady force, WITH advection: the exact steady state P (B(u, u) + V u + F0) = 0 against the fixed point of
    one step (root of step(u) - u)."""
    M = v214.model(adv=0.3)                                      # weaker advection: a unique steady state nearby
    n, P = M["n"], M["P"]
    F0 = np.random.default_rng(7).standard_normal(n)
    Ms = dict(M, F=lambda t: F0)
    B = lambda c, q: np.einsum("ijk,j,k->i", M["T"], c, q)
    print("3. steady fixed point with advection: max |fixed point - exact steady state| / max |u|, dt = 0.04 / 0.02 / 0.01")
    for sc in (0.2,):
        V = M["V"] * sc
        res = lambda u: np.concatenate([P @ (B(u, u) + V @ u + F0), (np.eye(n) - P) @ u])
        Uw, Sw, _ = np.linalg.svd(P)
        W = Uw[:, Sw > 1e-9]                                     # basis of range(P)
        Uz, Sz, _ = np.linalg.svd(P.T)
        Z = Uz[:, Sz > 1e-9]                                     # basis of range(P^T): P x = 0 <=> Z^T x = 0
        fw = lambda w: Z.T @ (B(W @ w, W @ w) + V @ (W @ w) + F0)
        w0 = np.linalg.solve(Z.T @ V @ W, -Z.T @ F0)             # the steady state without advection
        w = w0
        for _ in range(50):                                      # Newton with the exact Jacobian (B is bilinear)
            u = W @ w
            J = Z.T @ (np.einsum("ijk,jl,k->il", M["T"], W, u) + np.einsum("ijk,j,kl->il", M["T"], u, W) + V @ W)
            w = w - np.linalg.solve(J, fw(w))
        ue = W @ w
        assert np.abs(res(ue)).max() < 1e-9, np.abs(res(ue)).max()
        print("   max |lambda| of V = %.3g (|u| = %.2g)" % (np.abs(np.linalg.eigvals(V)).max(), np.abs(ue).max()))
        for label, name, k in SCHEMES:
            row = []
            for dt in (0.04, 0.02, 0.01):
                step = make_step(Ms, sc, name, k)
                if name in ("d1+BE", "V2-I") or k is None and name != "c":
                    f = lambda u: step(u, 0.0, dt, np.zeros(n))[0] - u
                    x = root(f, ue, tol=1e-13).x
                else:                                            # the stored g is part of the state
                    def f(x):
                        u, g = step(x[:n], 0.0, dt, x[n:] / dt)
                        return np.concatenate([u - x[:n], g * dt - x[n:]])
                    x = root(f, np.concatenate([ue, np.zeros(n)]), tol=1e-13).x[:n]
                row.append("%.1e" % (np.abs(x - ue).max() / np.abs(ue).max()))
            print("      %-8s %s" % (label, " / ".join(row)))


def steady_linear_table(dt=0.02):
    """The same without advection (affine step: the fixed point is solved directly), up to the stiff limit."""
    M = v214.model()
    n, P = M["n"], M["P"]
    I = np.eye(n)
    F0 = np.random.default_rng(7).standard_normal(n)
    M0 = dict(M, T=np.zeros_like(M["T"]), F=lambda t: F0)
    lam0 = np.abs(np.linalg.eigvals(M["V"])).max()
    scales = (0.2, 20.0, 2000.0)
    print("   without advection, dt = %g: max |fixed point - exact| / max |u| for max |lambda| dt = %s"
          % (dt, " / ".join("%.3g" % (lam0 * s * dt) for s in scales)))
    for label, name, k in SCHEMES:
        row = []
        for sc in scales:
            V = M["V"] * sc
            ue = np.linalg.lstsq(np.vstack([P @ V, I - P]), np.concatenate([-P @ F0, np.zeros(n)]), rcond=None)[0]
            step = make_step(M0, sc, name, k)

            def f(x):
                u, g = step(x[:n], 0.0, dt, x[n:] / dt)
                return np.concatenate([u, g * dt])
            b0 = f(np.zeros(2 * n))
            A = np.array([f(e) - b0 for e in np.eye(2 * n)]).T
            x = np.linalg.lstsq(np.eye(2 * n) - A, b0, rcond=None)[0]
            row.append("%.1e" % (np.abs(x[:n] - ue).max() / np.abs(ue).max()))
        print("      %-8s %s" % (label, " / ".join(row)))


def history_table(steps=80):
    """Requirement 4. (a) one very short step (dt * 1e-3, dt * 1e-6) in the middle of the run: the change of the
    final state. (b) the stored pressure gradient is multiplied by 10 once (what a short step does to the stored g
    with the collocated approximate projection: design/179 section 2): the change of the final state."""
    M = v214.model()
    u0 = M["P"] @ np.random.default_rng(1).standard_normal(M["n"])
    sc, T = 0.2, 1.0
    dt = T / steps
    print("4. history: max change of the state at T = 1 (%d steps, max |lambda| dt = %.2g), relative to max |u|"
          % (steps, np.abs(np.linalg.eigvals(M["V"] * sc)).max() * dt))
    for label, name, k in SCHEMES:
        if name in ("d1+BE", "V2-I"):
            continue
        base, tb = run(M, sc, name, k, u0, T, steps)
        row = []
        for eps in (1e-3, 1e-6):
            u, t = run(M, sc, name, k, u0, T, steps, short=dt * eps)
            ref_shift = v214.reference(M, u0, t, sc) - v214.reference(M, u0, tb, sc)   # the legitimate change (later time)
            row.append("%.1e" % (np.abs(u - base - ref_shift).max() / np.abs(base).max()))
        step = make_step(M, sc, name, k)
        u, g, t = u0.copy(), np.zeros(M["n"]), 0.0
        for i in range(steps):
            if i == steps // 2:
                g = 10.0 * g
            u, g = step(u, t, dt, g)
            t += dt
        row.append("%.1e" % (np.abs(u - base).max() / np.abs(base).max()))
        print("   %-8s short step 1e-3: %s   1e-6: %s   stored g x 10 once: %s" % (label, row[0], row[1], row[2]))


def contraction_table():
    """The split iteration g -> g is affine with the matrix T = -(1 - P) tau V (1 - tau V)^-1. Its spectral radius
    decides how many passes 'coupled' costs. In the D inner product P and V are self-adjoint, so the radius is below
    max |lambda| tau / (1 + max |lambda| tau)."""
    M = v214.model()
    n, P = M["n"], M["P"]
    I = np.eye(n)
    lam0 = np.abs(np.linalg.eigvals(M["V"])).max()
    print("5. contraction of the split iteration (spectral radius of T) and the passes for a factor 1e-6")
    for x in (0.1, 1.0, 10.0, 100.0, 1000.0):
        tauV = M["V"] * (x / lam0)
        T = -(I - P) @ tauV @ np.linalg.inv(I - tauV)
        r = np.abs(np.linalg.eigvals(T)).max()
        print("   max |lambda| tau = %-6g radius %.4f (bound %.4f)   passes %s"
              % (x, r, x / (1 + x), "%.0f" % (np.log(1e-6) / np.log(r)) if r > 0 else "1"))


def seed_table(seeds=range(12)):
    """Review of 8e745f2: the order of S1 in the stiff case depends on the random model. Ratios e160/e320 and
    e640/e1280 of the error at T = 1 for 12 seeds, V scaled so that max |lambda| is about 3e3."""
    print("6. S1 in the stiff case, 12 models (seeds): ratio e160/e320, e640/e1280, error at 320 steps, and c's error")
    out = []
    for sd in seeds:
        M = v214.model(seed=sd)
        sc = 3.0e3 / np.abs(np.linalg.eigvals(M["V"])).max()
        u0 = M["P"] @ np.random.default_rng(1).standard_normal(M["n"])
        refv = v214.reference(M, u0, 1.0, sc)
        e = {n: np.abs(run(M, sc, "S1", None, u0, 1.0, n)[0] - refv).max() for n in (160, 320, 640, 1280)}
        ec = np.abs(run(M, sc, "c", None, u0, 1.0, 320)[0] - refv).max()
        out.append((e[160] / e[320], e[640] / e[1280]))
        print("   seed %-2d  %.2f  %.2f   S1 %.1e   c %.1e" % (sd, e[160] / e[320], e[640] / e[1280], e[320], ec))
    r = np.array(out)
    print("   ratio e160/e320: %d of %d at least 3.5, %d below 2.5; e640/e1280: min %.2f"
          % ((r[:, 0] >= 3.5).sum(), len(r), (r[:, 0] < 2.5).sum(), r[:, 1].min()))


def exact_steady(M, V, F0):
    """P (B(u, u) + V u + F0) = 0, u in range(P): Newton with the exact Jacobian."""
    P = M["P"]
    Uw, Sw, _ = np.linalg.svd(P)
    W = Uw[:, Sw > 1e-9]
    Uz, Sz, _ = np.linalg.svd(P.T)
    Z = Uz[:, Sz > 1e-9]
    B = lambda c, q: np.einsum("ijk,j,k->i", M["T"], c, q)
    w = np.linalg.solve(Z.T @ V @ W, -Z.T @ F0)
    for _ in range(50):
        u = W @ w
        J = Z.T @ (np.einsum("ijk,jl,k->il", M["T"], W, u) + np.einsum("ijk,j,kl->il", M["T"], u, W) + V @ W)
        w = w - np.linalg.solve(J, Z.T @ (B(u, u) + V @ u + F0))
    return W @ w


def mismatch_table():
    """Review of 8e745f2: if the predictor's advection differs from the transport's (here by 1 %), the steady fixed
    point depends on dt at first order."""
    M = v214.model(adv=0.3)
    n = M["n"]
    F0 = np.random.default_rng(7).standard_normal(n)
    Ms = dict(M, F=lambda t: F0)
    sc = 0.2
    ue = exact_steady(M, M["V"] * sc, F0)
    print("7. steady fixed point of S1 (max error / max |u|) when the predictor's advection differs from the transport's:"
          " dt = 0.04 / 0.02 / 0.01 / 0.005")
    for ps in (1.0, 1.01):
        row = []
        for dt in (0.04, 0.02, 0.01, 0.005):
            step = make_step(Ms, sc, "S1", None, pred_scale=ps)
            x = root(lambda u: step(u, 0.0, dt, np.zeros(n))[0] - u, ue, tol=1e-14).x
            row.append(np.abs(x - ue).max() / np.abs(ue).max())
        print("   predictor advection x %.2f: %s" % (ps, " / ".join("%.1e" % v for v in row)))


if __name__ == "__main__":
    np.set_printoptions(linewidth=200)
    order_table()
    stiff_table()
    steady_table()
    steady_linear_table()
    history_table()
    contraction_table()
    seed_table()
    mismatch_table()
