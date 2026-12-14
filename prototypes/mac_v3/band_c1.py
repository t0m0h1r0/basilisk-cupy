"""#145 F (B's order (c-1)): the band translation with an interface in the prototype (MAC, VOF, donor transport) --
D's #518 sec. 94 (head beb4879; C's check #482 7467071277; the cell words: E #145 7467077018). Two arms of equal weight:
  form P   (D 94.1 (c-1), sec. 90): the carried value of each velocity control volume is the step's time average of
           the local closed solution: v_i = (1 - W_i) c_i + W_i u_i^n - X_i pi_i, c_i = the inflow-weighted upstream v,
           pi_i = dt V (G p)_i, D v = 0; then m1 u* = m0 u^n + F_in c - F_out v - pi; then the projection in the m1 inner
           product. W_i = I(F_out/m0), I(b) = (1 - e^{-b L}) / b, L = ln(m1/m0) / (m1/m0 - 1), X_i = (1 - W_i) / F_in.
  (A1m)    (D 85 / 86.4, #507): S = (s0 + s1) / 2 (s = sqrt(m)), [2 S^2 - L(F)] U + D^T lambda = 2 S g_n, D U = 0
           (g = s u), g_hat = 2 S U - g_n, then the orthogonal projection onto D (g / s1) = 0. L(F) u = F_in u_up - F_out u
           + (1/2) u (F_out - F_in) (the donor face value plus the skew term: D's ring_L with theta = 1).
  control  the prototype's step as it is (P1c x K-A: grid3.S1Box(carry="KA", form="P1c")), the perturbation as
           (perturbed - unperturbed) / eps, both runs with the same box.
Linear in the perturbation for P / (A1m) (the masses and fluxes are given): those two march u' itself (eps = 1) on the
full 2-D fields with sparse direct solves (no iterative tolerance). Masses from the prototype's VOF transport
(Transport3Box, donor, the base flow U = (1, 0)); the face fluxes from the mass differences along x accumulated from the
light-phase interior (x index 3N/4, F = C m0 there), D's BandF.flux.
Configuration (Y7's type, D 94.2): N x N periodic, band [N/8 + a, 3N/8 + a) (a = 0 or 2/3), U = (1, 0), no viscosity,
the y wave number 4 perturbation L (the vortex at x index 25) or S (smooth) (eprime.y7_fields), density ratio 10, 100,
1e3; C = 1/4 .. 1/32 (dt = C h); read when the band has moved one cell. NOT CCD (the prototype's MAC / VOF).
"""

from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

N = 32
CS = (0.25, 0.125, 0.0625, 0.03125)
A23 = 2.0 / 3.0
RATIOS = (10.0, 100.0, 1e3)
CELLS = tuple((ic, a) for a in (0.0, A23) for ic in ("L", "S"))


# ---------------------------------------------------------------- the prototype's grid, band, masses and fluxes
class Band:
    """One configuration (n, ratio, a, C): the prototype's VOF over one cell of travel (1/C steps)."""

    def __init__(self, n=N, ratio=10.0, a=0.0, C=0.25):
        from prototypes.mac_v3.grid3 import Grid3, Transport3Box
        self.n, self.ratio, self.a, self.C = n, ratio, a, C
        self.g = g = Grid3(n, True, True, rho=(1.0, 1.0 / ratio))
        self.h, self.V = g.h, g.V
        self.dt = C * g.h
        self.nc = int(round(1.0 / C))
        i = np.arange(n)
        col = np.clip(np.minimum(i + 1.0, 3 * n / 8 + a) - np.maximum(i + 0.0, n / 8 + a), 0.0, 1.0)
        T = Transport3Box(g, carry="donor")
        one, zero = np.ones((n, n)), np.zeros((n, n))
        self.f = [col[:, None] * np.ones((1, n))]
        for _ in range(self.nc):
            f1, _, _ = T.step(self.f[-1], one.copy(), zero.copy(), one.copy(), zero.copy(), self.dt)
            self.f.append(np.asarray(f1, float))
        self.m = [np.concatenate([x.ravel() for x in g.face_mass(fk)]) for fk in self.f]
        self._ops()

    def _ops(self):
        """D (cells x (u, v)), G = -D^T, the upstream shift along x (u-CV i <- i - 1, v-CV column i <- i - 1)."""
        n, h = self.n, self.h
        m2 = n * n
        idx = np.arange(m2).reshape(n, n)
        rows, cols, vals = [], [], []
        for i in range(n):
            for j in range(n):
                c = idx[i, j]
                rows += [c, c, c, c]
                cols += [idx[(i + 1) % n, j], idx[i, j], m2 + idx[i, (j + 1) % n], m2 + idx[i, j]]
                vals += [1.0 / h, -1.0 / h, 1.0 / h, -1.0 / h]
        self.D = sp.csr_matrix((vals, (rows, cols)), shape=(m2, 2 * m2))
        self.G = (-self.D.T).tocsr()
        up = np.concatenate([idx.ravel() * 0 + np.roll(idx, 1, 0).ravel(), m2 + np.roll(idx, 1, 0).ravel()])
        self.Sup = sp.csr_matrix((np.ones(2 * m2), (np.arange(2 * m2), up)), shape=(2 * m2, 2 * m2))

    def flux(self, k, m0=None, m1=None):
        """F_out per CV over step k (x-flow): accumulated from the light interior (x index 3n/4, F = C m0)."""
        n = self.n
        m0 = self.m[k] if m0 is None else m0
        m1 = self.m[k + 1] if m1 is None else m1
        F = np.zeros(2 * n * n)
        i0 = (3 * n) // 4
        for b in range(2):
            a0 = m0[b * n * n:(b + 1) * n * n].reshape(n, n)
            a1 = m1[b * n * n:(b + 1) * n * n].reshape(n, n)
            Fb = np.zeros((n, n))
            Fb[i0] = self.C * a0[i0]
            for s in range(1, n):
                i = (i0 + s) % n
                Fb[i] = Fb[(i - 1) % n] + a0[i] - a1[i]
            F[b * n * n:(b + 1) * n * n] = Fb.ravel()
        return F

    def flux_residual(self, k):
        """The loop closure: m1 = m0 + F_in - F_out at the reference CV (the one the accumulation did not use)."""
        F = self.flux(k)
        res = self.m[k] + self.Sup @ F - F - self.m[k + 1]
        return float(np.abs(res).max() / self.m[k].max())

    # ---- the pressure solves (gauge: sum p = 0) ----
    def saddle(self, A, cG, rhs, cons=None):
        """A v + cG p = rhs, D v = cons, sum p = 0 (cG: the pressure's column block)."""
        m2 = self.n * self.n
        one = sp.csr_matrix(np.ones((1, m2)))
        K = sp.bmat([[A, cG, None], [self.D, None, one.T], [None, one, None]], format="csc")
        extra = (m2 + 1,) + rhs.shape[1:]
        R = np.concatenate([rhs, np.zeros(extra) if cons is None else cons], axis=0)
        return spla.splu(K).solve(R)[:2 * m2]

    def project(self, m1, u):
        """u - m1^{-1} G phi with D(...) = 0 (the m1 inner product)."""
        return self.saddle(sp.diags(m1), self.G, _c(m1, u) * u)


def _c(w, u):
    """w as a column when u is a matrix (several fields at once)."""
    return w[:, None] if u.ndim > 1 else w


def coef(m0, m1, Fin, Fout):
    """W, X of D 94.1 (every CV has F_in > 0 in the band translation)."""
    r = m1 / m0
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.where(np.abs(r - 1.0) > 1e-14, np.log(r) / (r - 1.0), 1.0)
        b = Fout / m0
        W = np.where(b > 1e-300, (1.0 - np.exp(-b * L)) / b, L)
    X = (1.0 - W) / Fin
    return W, X


def step_P(B, k, u):
    """Form P over step k (u: 2 n^2, the perturbation; no force)."""
    m0, m1 = B.m[k], B.m[k + 1]
    F = B.flux(k)
    Fin = B.Sup @ F
    W, X = coef(m0, m1, Fin, F)
    A = sp.eye(F.size) - sp.diags(1.0 - W) @ B.Sup
    cG = sp.diags(X * B.dt * B.V) @ B.G
    c = lambda w: _c(w, u)                                     # noqa: E731
    v = B.saddle(A.tocsr(), cG, c(W) * u)
    pi = (c(W) * u + c(1.0 - W) * (B.Sup @ v) - v) / c(X)     # = dt V (G p): the v equation solved for pi
    us = (c(m0) * u + c(Fin) * (B.Sup @ v) - c(F) * v - pi) / c(m1)
    return B.project(m1, us)


def step_A1m(B, k, u):
    """(A1m) over step k (u: the perturbation)."""
    m0, m1 = B.m[k], B.m[k + 1]
    s0, s1 = np.sqrt(m0), np.sqrt(m1)
    S = 0.5 * (s0 + s1)
    F = B.flux(k)
    Fin = B.Sup @ F
    Lop = sp.diags(Fin) @ B.Sup - sp.diags(F) + sp.diags(0.5 * (F - Fin))
    A = sp.diags(2.0 * S * S) - Lop
    c = lambda w: _c(w, u)                                     # noqa: E731
    U = B.saddle(A.tocsr(), B.G, c(2.0 * S * s0) * u)          # (D^T lambda = -G lambda)
    ghat = c(2.0 * S) * U - c(s0) * u
    return B.project(m1, ghat / c(s1))


STEPS = {"P": step_P, "A1m": step_A1m}


L_COL = lambda n: 3 * n // 8 + 1                               # noqa: E731  D's y7_init (482_74 l. 261): the column
#   next to the band's front edge (N = 32: 13). eprime.y7_fields puts L at x index 25 (its N = 64 value), which at
#   N = 32 lies deep in the light phase (C #588: 30-42 % off D's model). The same column for a = 0 and 2/3, as D's model.


def y7_pert(n, ic, eps=1.0, my=4, mx=4):
    """eprime.y7_fields' perturbation with L at D's column (u' and v', the base flow not added)."""
    h = 1.0 / n
    I, J = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    if ic == "L":
        psi = np.where(I == L_COL(n), 1.0, 0.0) * np.cos(2 * math.pi * my * J / n) * eps / (2 * math.pi * my)
    else:
        psi = np.cos(2 * math.pi * mx * I / n) * np.cos(2 * math.pi * my * J / n) * eps / (2 * math.pi * my)
    return (np.roll(psi, -1, 1) - psi) / h, -(np.roll(psi, -1, 0) - psi) / h


def init_pert(B, ic):
    """The perturbation (eps = 1: linear), (u', v') flattened."""
    u, v = y7_pert(B.n, ic)
    return np.concatenate([u.ravel(), v.ravel()])


def march(ratio, C, a, ic, form, n=N):
    """Returns the perturbation after one cell of travel, as g = sqrt(m) u' normalised by the initial norm."""
    B = Band(n, ratio, a, C)
    u = init_pert(B, ic)
    n0 = float(np.linalg.norm(np.sqrt(B.m[0]) * u))
    for k in range(B.nc):
        u = STEPS[form](B, k, u)
    return np.sqrt(B.m[-1]) * u / n0


# ---------------------------------------------------------------- the control: the prototype's step as it is
BASE_EPS, BASE_TOL = 1e-6, 1e-13


def march_base(ratio, C, a, ic, n=N, eps=BASE_EPS, tol=BASE_TOL):
    """P1c x K-A (grid3.S1Box(carry="KA", form="P1c")): (perturbed - unperturbed) / eps after one cell, as g / n0."""
    from prototypes.mac_v3.grid3 import S1Box
    B = Band(n, ratio, a, C)
    g = B.g
    fU, fS = B.f[0].copy(), B.f[0].copy()
    uU, vU = np.ones((n, n)), np.zeros((n, n))
    du, dv = y7_pert(n, ic, eps=eps)
    uS, vS = 1.0 + du, dv
    IU = S1Box(g, tol=tol, uref=1.0, carry="KA", form="P1c")
    IS = S1Box(g, tol=tol, uref=1.0, carry="KA", form="P1c")
    m0 = np.concatenate([x.ravel() for x in g.face_mass(fU)])
    x0 = np.concatenate([(uS - uU).ravel(), (vS - vU).ravel()]) / eps
    n0 = float(np.linalg.norm(np.sqrt(m0) * x0))
    for s_ in range(B.nc):
        fU, uU, vU = IU.step(fU, uU, vU, s_ * B.dt, B.dt)
        fS, uS, vS = IS.step(fS, uS, vS, s_ * B.dt, B.dt)
    m1 = np.concatenate([x.ravel() for x in g.face_mass(fU)])
    x1 = np.concatenate([(uS - uU).ravel(), (vS - vU).ravel()]) / eps
    return np.sqrt(m1) * x1 / n0


# ---------------------------------------------------------------- readings
def seqd(ratio, a, ic, form, Cs=CS):
    f = march_base if form == "base" else (lambda r, C, aa, i: march(r, C, aa, i, form))
    xs = [f(ratio, C, a, ic) for C in Cs]
    return [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(len(Cs) - 1)]


WORD_SPREAD, WORD_LINE, WORD_FLOOR = 2.0, 3.3, 1e-11          # E #145 7467077018


def word(r1, r2, a, d=None):
    """The cell word (E's spec #145 7467077018, D's 482_c_band_book_spec.word)."""
    if d is not None and (min(d) < WORD_FLOOR or not all(math.isfinite(x) for x in d)):
        return "読めない（退化）"
    if not (math.isfinite(r1) and math.isfinite(r2)) or min(r1, r2) <= 0:
        return "読めない（退化）"
    if max(r1, r2) / min(r1, r2) > WORD_SPREAD:
        return "読めない（位相で散る）"
    val = min(r1, r2) if a == 0 else math.sqrt(r1 * r2)
    return "当たり" if val >= WORD_LINE else "外れ"


def cell_rows(forms=("P", "A1m", "base")):
    """{(ratio, ic, a, form): {"d", "r", "gm", "word"}} over the 12 cells."""
    out = {}
    for ratio in RATIOS:
        for ic, a in CELLS:
            for form in forms:
                d = seqd(ratio, a, ic, form)
                r1, r2 = d[0] / d[1], d[1] / d[2]
                out[(ratio, ic, a, form)] = {"d": d, "r": [r1, r2], "gm": math.sqrt(r1 * r2), "word": word(r1, r2, a, d)}
    return out


def counts(rows, form):
    ws = [v["word"] for k, v in rows.items() if k[3] == form]
    hit = sum(w == "当たり" for w in ws)
    unread = sum(w.startswith("読めない") for w in ws)
    return (hit, unread, len(ws) - hit - unread)


HARD_CS = (0.25,)
HARD_RATIOS = (10.0, 1e2, 1e3, 1e4, 1e5, 1e6)


def hard_line(ratio, n=N):
    """D's rounding line for the norm rows: max(1e-9, 100 x ratio x 4n x eps_machine)."""
    return max(1e-9, 100.0 * ratio * 4 * n * np.finfo(float).eps)


def one_step_norm(B, k, form):
    """The 2-norm of the one-step map on g = sqrt(m) u restricted to D(g / s0) = 0 (the mass inner product): the map
    applied to an m0-orthonormal basis Z of ker D (u = Z c, ||g|| = ||c||), then the largest singular value of
    diag(s1) Phi Z."""
    import scipy.linalg as sla
    if getattr(B, "_Z", None) is None:                          # ker D: the same for every step of the band
        B._Z = sla.null_space(B.D.toarray())
    Z = B._Z
    R = np.linalg.cholesky(Z.T @ (B.m[k][:, None] * Z))
    Zm = Z @ np.linalg.inv(R.T)
    Phi = STEPS[form](B, k, Zm)
    return float(np.linalg.norm(np.sqrt(B.m[k + 1])[:, None] * Phi, 2))


def hard_rows(form, a):
    """Per density ratio (C = 1/4): the largest one-step growth (power estimate), the total mass change, the u-line
    momentum change of one step and the image of the uniform field (1 on the u-CVs, 0 on the v-CVs) minus itself."""
    out = {}
    for ratio in HARD_RATIOS:
        B = Band(N, ratio, a, HARD_CS[0])
        m2 = N * N
        grow = mom = unif = 0.0
        x = init_pert(B, "S")
        for k in range(B.nc):
            grow = max(grow, one_step_norm(B, k, form))
            x1 = STEPS[form](B, k, x)
            mom = max(mom, abs(float((B.m[k + 1][:m2] * x1[:m2]).sum() - (B.m[k][:m2] * x[:m2]).sum())) /
                      float((B.m[k][:m2] * np.abs(x[:m2])).sum()))
            one = np.concatenate([np.ones(m2), np.zeros(m2)])
            unif = max(unif, float(np.abs(STEPS[form](B, k, one) - one).max()))
            x = x1
        dm = abs(float(B.m[-1].sum() - B.m[0].sum())) / float(B.m[0].sum())
        out[ratio] = {"growth_minus_1": grow - 1.0, "line": hard_line(ratio), "mass": dm, "momentum": mom, "uniform": unif}
    return out


ASYM_CS = (0.25, 0.125, 0.0625, 0.03125, 1 / 64, 1 / 128, 1 / 256)


def asym_rows():
    """Record (not a pass / fail row): density ratio 100, a = 0, C = 1/4 .. 1/256, the five successive ratios."""
    out = {}
    for ic in ("L", "S"):
        for form in ("P", "A1m"):
            d = seqd(100.0, 0.0, ic, form, ASYM_CS)
            out["%s_%s" % (ic, form)] = {"d": d, "r": [d[j] / d[j + 1] for j in range(len(d) - 1)]}
    return out


def phases(a=A23, n=N, Cs=CS):
    """The in-step phase at which the band's front edge crosses a face (front at 3n/8 + a + k C cells)."""
    out = {}
    for C in Cs:
        ph = set()
        for k in range(int(round(1 / C))):
            p = 3 * n / 8 + a + k * C
            if math.floor(p + C - 1e-12) > math.floor(p + 1e-12):
                ph.add(round((math.floor(p + 1e-12) + 1 - p) / C, 4))
        out[str(C)] = sorted(ph)
    return out


# ---------------------------------------------------------------- tool rows
K3_D = {"P": (1.633e-03, 4.078e-04, 1.028e-04), "A1m": (1.416e-03, 3.485e-04, 8.695e-05)}   # D 94.3: 1e3, S, a = 0
K3_L = (30.0, (1.690e-03, 4.589e-04, 1.134e-04))           # C #588: density ratio 30 (outside the cells), L, a = 0, P
TOOL_LINES = {"shift": 1e-12, "flux": 1e-12, "K3": 1e-3, "S1": 0.1}


def tools():
    ok, info = {}, {}
    sh, fl, crossing = 0.0, 0.0, 0
    for a in (0.0, A23):
        for C in (0.25, 0.0625):
            B = Band(N, 100.0, a, C)
            sh = max(sh, float(np.abs(B.f[-1] - np.roll(B.f[0], 1, 0)).max()))
            fl = max(fl, max(B.flux_residual(k) for k in range(B.nc)))
            if a == A23 and C == 0.25:
                crossing = max(int((np.abs(B.f[k + 1][:, 0] - B.f[k][:, 0]) > 1e-12).sum()) for k in range(B.nc))
    ok["K1"], info["K1"] = bool(sh <= TOOL_LINES["shift"] and crossing >= 3), {"shift": sh, "changed_cells_max": crossing}
    ok["K2"], info["K2"] = bool(fl <= TOOL_LINES["flux"]), fl
    k3 = {}
    for form, want in K3_D.items():
        d = seqd(1e3, 0.0, "S", form)
        k3[form] = {"d": d, "rel": [x / y - 1 for x, y in zip(d, want)]}
    dL = seqd(K3_L[0], 0.0, "L", "P")
    k3["P_L30"] = {"d": dL, "rel": [x / y - 1 for x, y in zip(dL, K3_L[1])]}
    ok["K3"] = bool(all(abs(r) <= TOOL_LINES["K3"] for v in k3.values() for r in v["rel"]))
    info["K3"] = k3
    # S1 (sensitivity): form P with W = 1/2 (no closed-form average) moves K3's differences by more than 10 %
    global coef
    real = coef
    try:
        coef = lambda m0, m1, Fin, Fout: (0.5 + 0 * m0, 0.5 / Fin)   # noqa: E731
        d = seqd(1e3, 0.0, "S", "P")
    finally:
        coef = real
    rel = max(abs(x / y - 1) for x, y in zip(d, K3_D["P"]))
    ok["S1"], info["S1"] = bool(rel >= TOOL_LINES["S1"]), rel
    return ok, info


# ---------------------------------------------------------------- D's model numbers (#518 94.3, head beb4879)
D_HEAD = "beb4879"
D_CELLS = {   # (ratio, ic, a): {form: (r1, r2)}
    (10.0, "L", 0.0): {"P": (4.01, 4.02), "A1m": (3.73, 3.85), "base": (2.45, 2.21)},
    (10.0, "S", 0.0): {"P": (4.00, 4.01), "A1m": (3.78, 3.87), "base": (2.12, 2.06)},
    (10.0, "L", A23): {"P": (2.24, 4.46), "A1m": (3.12, 4.44), "base": (2.42, 2.06)},
    (10.0, "S", A23): {"P": (3.90, 3.65), "A1m": (4.03, 3.71), "base": (2.45, 1.73)},
    (100.0, "L", 0.0): {"P": (2.82, 2.79), "A1m": (2.26, 2.41), "base": (2.34, 2.34)},
    (100.0, "S", 0.0): {"P": (3.94, 3.91), "A1m": (3.61, 3.10), "base": (2.10, 2.06)},
    (100.0, "L", A23): {"P": (1.08, 5.60), "A1m": (1.77, 6.32), "base": (2.55, 2.04)},
    (100.0, "S", A23): {"P": (3.44, 2.62), "A1m": (3.61, 2.76), "base": (2.46, 1.76)},
    (1e3, "L", 0.0): {"P": (3.14, 2.44), "A1m": (2.03, 1.76), "base": (3.40, 3.08)},
    (1e3, "S", 0.0): {"P": (4.00, 3.97), "A1m": (4.06, 4.01), "base": (2.11, 2.05)},
    (1e3, "L", A23): {"P": (1.69, 8.62), "A1m": (2.50, 6.32), "base": (2.43, 2.08)},
    (1e3, "S", A23): {"P": (3.59, 2.36), "A1m": (3.74, 2.66), "base": (2.48, 1.76)},
}
D_COUNTS = {"P": (5, 2, 5), "A1m": (5, 2, 5), "base": (0, 0, 12)}      # E #145 7467077018 4 / D 94.3

PRED_SOURCE = "D：#518 94 節（head beb4879。C の確かめ #482 7467071277）、E の升目の語 #145 7467077018。A：その読み"
PRED = {
    "堅い": {"D": "94.2 堅い（合否）：総質量・u の線の運動量の和・一様な並進が丸め。1 ステップの質量のノルムの比 ≤ 1（密度比 10〜1e6）。"
                  "ノルムの最大 − 1（C = 1/4）：形 P・(A1m) とも a = 0・2/3 で ≤ 1.3e-15。V0・V4 の線：g の上の写像の 2 ノルム − 1 が"
                  "丸めの線 max(1e-9, 100 × 密度比 × 4n × ε) 以下",
             "A": "形 P・(A1m) × a = 0・2/3 × 密度比 10〜1e6（C = 1/4、全てのステップ）：ノルム − 1 ≤ その線、総質量の変化 ≤ 1e-12、"
                  "u の線の運動量の変化 ≤ 1e-12（相対）、一様な場の像 − 1 ≤ 1e-12"},
    "升目": {"D": "94.3：12 升目の比 2 つ（r1 ＝ (1/4→1/8→1/16)、r2 ＝ (1/8→1/16→1/32)）。語は E の仕様（開き > 2.0 は読めない。a = 0 は"
                  "小さい方、a = 2/3 は相乗平均が 3.3 以上で当たり）。当たり・読めない・外れ：形 P 5・2・5、(A1m) 5・2・5、基準 0・0・12。"
                  "全体の語「界面の在る時の時間 2 次」：成立しない（どの形も）",
             "A": "升目ごとに本の語を出し、模型の語（D_CELLS に word を当てた物）と並べる。全体の語は、外れ 0・読めない 0 の時だけ「成立」"},
    "大きさ": {"D": "94.2：同じ刻みの逐次の差の、基準に対する倍率（基準 ÷ その形）。基準 ÷ 形 P 5.7〜212、÷ (A1m) 6.0〜81。記録",
               "A": "記録（語は無い）"},
    "漸近": {"D": "94.2：密度比 100・a = 0、C = 1/256 まで（比 5 つ）。縁の近く：形 P 2.82・2.79・3.44・4.66・5.62、(A1m) 2.26・2.41・2.76・"
                  "3.18・3.55。滑らか：形 P 3.94・3.91・3.96・4.09・4.12、(A1m) 3.61・3.10・2.99・3.24・3.56。合否に入れない",
             "A": "記録（語は無い）"},
    "位相": {"D": "94.2：a = 2/3 の、縁が面を途中で越えるステップの位相：C = 1/4・1/8・1/16・1/32 で 0.3333・0.6667・0.3333・0.6667",
             "A": "記録（台本の phases：帯の前の縁の位置から）"},
}


def main(argv=None):
    import json
    import os
    import sys
    import time
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--tools"]:
        ok, info = tools()
        print("TOOLS " + " ".join("%s=%s" % kv for kv in ok.items()), flush=True)
        print("TOOLS-INFO " + json.dumps(info, default=str), flush=True)
        return 0 if all(ok.values()) else 1
    out = argv[0]
    if os.path.exists(out):
        print("stage=stopped (output exists)", flush=True)
        return 2
    t0 = time.time()
    ok, info = tools()
    print("TOOLS " + " ".join("%s=%s" % kv for kv in ok.items()), flush=True)
    rec = {"pred": PRED, "pred_source": PRED_SOURCE, "tools": ok, "tools_info": info, "d_head": D_HEAD,
           "note": "CCD ではない（試作の MAC・VOF・提供側の輸送）。形 P・(A1m) は擾乱について線形（質量と流束は与える）：擾乱そのものを 2 次元の場で進めた"}
    if not all(ok.values()):
        rec["words"] = {"all": "読まない（道具の行）"}
        json.dump(rec, open(out, "w"), ensure_ascii=False, default=float, indent=1)
        print("stage=stopped (tools)", flush=True)
        return 1
    hard = {"%s_%s" % (form, "0" if a == 0 else "2/3"): hard_rows(form, a) for form in ("P", "A1m") for a in (0.0, A23)}
    print("stage=hard %.0fs" % (time.time() - t0), flush=True)
    rows = cell_rows()
    print("stage=cells %.0fs" % (time.time() - t0), flush=True)
    asym = asym_rows()
    print("stage=asym %.0fs" % (time.time() - t0), flush=True)
    rec.update(words(hard, rows), hard=hard, asym=asym, phases=phases(), seconds=time.time() - t0,
               cells={"%g_%s_%s_%s" % (k[0], k[1], "0" if k[2] == 0 else "2/3", k[3]): v for k, v in rows.items()})
    json.dump(rec, open(out, "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
    print("WORDS " + " ".join("%s=%s" % (k, v) for k, v in rec["summary"].items()), flush=True)
    print("stage=done", flush=True)
    return 0


def words(hard, rows):
    """The words: the hard rows (pass / fail), the cells (the run's word next to the model's), the overall word."""
    w = {}
    for key, per in hard.items():
        okh = all(v["growth_minus_1"] <= v["line"] and v["mass"] <= 1e-12 and v["momentum"] <= 1e-12
                  and v["uniform"] <= 1e-12 for v in per.values())
        w["堅い_" + key] = "当たり" if okh else "外れ"
    model = {}
    for k, v in D_CELLS.items():
        for form, (r1, r2) in v.items():
            model[k + (form,)] = word(r1, r2, k[2])
    same = {f: sum(rows[k]["word"] == model[k] for k in rows if k[3] == f) for f in ("P", "A1m", "base")}
    cnt = {f: counts(rows, f) for f in ("P", "A1m", "base")}
    overall = {f: ("成立" if cnt[f][1] == 0 and cnt[f][2] == 0 else "成立しない") for f in cnt}
    size = {}
    for k, v in rows.items():
        if k[3] in ("P", "A1m"):
            b = rows[k[:3] + ("base",)]["d"]
            size["%g_%s_%s_%s" % (k[0], k[1], "0" if k[2] == 0 else "2/3", k[3])] = [x / y for x, y in zip(b, v["d"])]
    return {"summary": dict(w, **{"升目_" + f: "%d・%d・%d" % cnt[f] for f in cnt},
                            **{"全体_" + f: overall[f] for f in overall}),
            "model_words": {"%g_%s_%s_%s" % (k[0], k[1], "0" if k[2] == 0 else "2/3", k[3]): v for k, v in model.items()},
            "same_as_model": same, "size": size}


if __name__ == "__main__":
    raise SystemExit(main())
