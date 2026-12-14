"""#145 G6, condition 10: the separate check (B #145 7482944841 2; D #518 102.3, head f82900d, #482 order 137; E's
reading spec v137-1.0, #145 7483080546). Not stage 1b's record: a separate problem, a separate record.

THE PROBLEM RUN (record line 1): ONE problem -- static scalar diffusion, configuration (1, 2), phase a = 1/4, ratio 10,
the "+" phase's band made thin (interfaces psi = k + 6.25/16 and k + 10.25/16; stage 1: 4.25 / 12.25), the
manufactured solution u = V(psi) [1 + cos(2 pi w + 0.7)] (V as stage 1's; it has a mean along the interface).
The cut cells' band is stage 1's second-order form: NOT CCD and NOT derived from CCD. The pure phases' interior is the
line-wise T = I - (h^2/24) D2 derived from CCD (blocks m >= 6). Not the pressure projection, not a moving interface,
not two-phase CCD. Words say "seen", not "proved".
Arms (stage 1b's three): (M) line-wise T + stage 1b's right side (uncut cells: the source's point value x |cell|; cut
sub-cells: the integral); (C1) T = I + the same right side; (C0) T = I + the integral right side.
Grids: q = 9, 17, 25, 33 (N = 16 q; 6.25 q's fractional part 0.25 on every grid: one phase of the grid against the
interface -- E's v137-1.0 0 (b)). Read on the last two pairs.
far_fraction (recorded, TK3): the share of ALL sub-cells (cut ones included) with distance > 1/8 (E #598 minor).
Regions (D's script): [切られたセル] / [近傍] (uncut, distance <= 1/16) / [内部] (distance > 1/16) / [遠] (distance > 1/8);
the distance is Geo.dist at the sub-cell centroid; errors over max|u|. The far region read three ways:
  R1a  max |e - mean(e[内部])| over [遠]   (D's reading)
  R1b  max |e - mean(e[遠])|  over [遠]
  R1c  max e[遠] - min e[遠]              (does not depend on the constant)
The constant: D's / stage 1's solve fixes phi's area-weighted mean to the exact one; the readings subtract as above.
(M) / (C1)'s right side does not sum to zero (r ~ h^3): the solve absorbs the sum through the multiplier (the
subtracted amount sum(rhs) / nP is recorded per grid with its ratio to max|rhs|: "右辺が整合しない状態の次数").
The floor: stage 1's (3 right-side draws of 1e-15 max|rhs| at the last grid, 10 x).
Usage: OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python -m prototypes.cutcell2d.cond10 <runs dir> <out.json>
       python -m prototypes.cutcell2d.cond10 --tools
"""

from __future__ import annotations

import json
import math
import os
import resource
import sys
import time

import numpy as np

from prototypes.cutcell2d import model as Mo
from prototypes.cutcell2d import stage1 as S1
from prototypes.cutcell2d import stage1b as SB
from prototypes.cutcell2d import tline as TL

# ---------------------------------------------------------------- the problem (D #518 102.3, head f82900d)
CFG, A_PH, RATIO, CM, TH = (1, 2), 0.25, 10.0, 1.0, 0.7
NEAR, FAR = 1.0 / 16, 1.0 / 8
QS = (9, 17, 25, 33)
NS = tuple(16 * q for q in QS)
FORMS = ("M", "C1", "C0")
KMAX = 14                                      # the layer profile: cells 0..14 from the interface
DRAWS = 3                                      # the floor's right-side draws (stage 1)
D_HEAD = "f82900d"

# ---------------------------------------------------------------- E's lines (v137-1.0, #145 7483080546), as named constants
LINE_HI = 3.8                                  # 3 #3: every one of the six >= 3.8
BAND_2 = (1.5, 2.4)                            # 3 #4: every one in [1.5, 2.4]
RATIO_TOL = 0.2                                # 3 #4: (M) / (C0) (R1c) at the last 3 grids within +-20 % of their geometric mean
CTRL_BAND = (1.8, 2.2)                         # 3 control: (C0), (C1) R1a/b/c last two slopes all in it
TK1_REC_TOL, TK1_SELF_TOL = 1e-3, 1e-9         # TK1: D's 98.1 values (relative), stage 1b's function (relative)
TK1_REC = {("M", "際セル"): 1.028e-02, ("M", "内部"): 1.552e-02, ("C0", "際セル"): 1.045e-02, ("C0", "内部"): 2.859e-03}
TK2_JUMP, TK2_SRC = 1e-6, 1e-5                 # TK2: u, beta d_n u continuous (x max); source = numerical div (x max)
TK3_FRAC, TK3_DMAX, TK3_DTOL = (0.17, 0.21), 0.1677, 0.005
TK4_C0, TK4_MC1, TK4_IDENT = 1e-12, 1e-8, 1e-10
TK7_BAND = (1.6, 2.4)
TK8_ADD, TK8_TOL = 0.37, 1e-12
TK9_NS, TK9_FRAC = (48, 64, 96, 144), 0.1
# A's own tool row (TA): E's table in v137-1.0 0 (a), from D's script (head f82900d) at N = 48, 80 -- (M), R1a/b/c
TA_REC = {48: (8.28e-04, 7.45e-04, 1.37e-03), 80: (6.61e-05, 6.46e-05, 1.28e-04)}
TA_TOL = 6e-3                                  # three digits printed: half a unit in the last digit is < 6e-3 relative

PRED_SOURCE = ("E：読みの仕様 v137-1.0（#145 7483080546）。B：#145 7482944841。D：#518 102 節（head f82900d、順 137）。"
               "D の見込みは記録に並べるだけ（語・判定に使わない）")
PRED = {
    "R-1": {"E": "(M) の [遠] の R1a・R1b・R1c の最後の 2 対の傾き（6 つ）。全て LINE_HI = 3.8 以上：層の外でも内部の高次が保たれる／"
                 "全て BAND_2 = 1.5〜2.4 で (M)÷(C0)（R1c）の最後の 3 格子が幾何平均の ±RATIO_TOL = 20 % の内：層の外に 2 次の成分が残る／"
                 "ほかは読めない（5a〜5d）。先に対照：(C0)・(C1) の 6 つが CTRL_BAND = 1.8〜2.2",
            "D": "2 の近く・(M)÷(C0) ≈ 0.17"},
    "R-2": {"E": "(M) の [内部]（R1a）の最後の 2 対の傾き。記録のみ（3.8 以上でも「戻る」と読まない）", "D": "下がって 2 へ"},
    "R-3": {"E": "(M)÷(C0) の [近傍]、層の山の場所・高さ・高さの傾き。記録のみ", "D": "5 倍・山は 2 セル"},
    "R-4": {"E": "厳密解を入れた残りの、切られていないセルの最大と場所（腕ごと）。記録のみ", "D": "1.2〜1.3 で減らない"},
    "R-5": {"E": "右辺の和 r の格子ごとの値と傾き（(M)・(C1)。(C0) は丸め）。記録のみ", "D": "傾き 3（N = 528 で 6.7e-8）"},
    "R-6": {"E": "(C1)÷(C0) の [遠]。記録のみ", "D": "2.6"},
}
NOT_SAID = ("言わない事：A の本の格子での値を D の最小の組の値から（逆も）。出所（S1・S3）。位相・比のほかの組。圧力の射影。"
            "語 3 は M1 の成立の条件の 1 つで、これだけで「成立」とは書かない（B #145 7482944841 1）")


# ---------------------------------------------------------------- the manufactured solution (D's script, copied)
class ExactMean(Mo.Exact):
    """u = V(psi) G(w), G = c_m + cos(2 pi w + theta); c_m = 0, theta = 0 gives Mo.Exact."""

    def __init__(self, g, cm=CM, th=TH):
        super().__init__(g)
        self.cm, self.th = cm, th

    def G(self, w):
        return self.cm + np.cos(2 * np.pi * w + self.th)

    def u(self, x, y):
        g = self.g
        return self.V(g.psi(x, y)) * self.G(-g.q * x + g.p * y)

    def flux(self, x, y, beta):
        g = self.g
        s, w = g.psi(x, y), -g.q * x + g.p * y
        W = np.sin(2 * np.pi * s) + self.c0
        Gw, dG = self.G(w), -2 * np.pi * np.sin(2 * np.pi * w + self.th)
        Vs = self.V(s)
        return W * Gw * g.p + beta * Vs * dG * (-g.q), W * Gw * g.q + beta * Vs * dG * g.p


def source(g, ex, x, y, beta):
    """div(beta grad u) of ExactMean."""
    s, w = g.psi(x, y), -g.q * x + g.p * y
    return (g.p ** 2 + g.q ** 2) * (2 * np.pi * np.cos(2 * np.pi * s) * ex.G(w)
                                    - 4 * np.pi ** 2 * beta * ex.V(s) * np.cos(2 * np.pi * w + ex.th))


def beta_of(g, s):
    z = np.asarray(s) - np.floor(s)
    return np.where((z > g.xi0) & (z < g.xi1), g.r, 1.0)


def geo_new(a=A_PH, r=RATIO):
    return Mo.Geo(CFG[0], CFG[1], (6 + a) / 16.0, (10 + a) / 16.0, r)


def frac_phase(q):
    """6.25 q's fractional part (E v137-1.0 0 (b): 0.25 on every grid read)."""
    return round((6.25 * q) % 1.0, 12)


# ---------------------------------------------------------------- one grid
class Grid:
    def __init__(self, n, new=True, cm=CM, th=TH):
        self.n = n
        self.g = geo_new() if new else S1.geo(CFG, A_PH, RATIO)
        self.m = Mo.Mesh(n, self.g)
        self.ex = ExactMean(self.g, cm, th)
        self.F, self.f0 = Mo.exact_fluxes(self.m, self.ex)
        f = self.f0.copy()
        for P, c in enumerate(self.m.cells):
            if not c["cut"]:
                f[P] = float(source(self.g, self.ex, c["xc"][0], c["xc"][1], c["beta"])) * c["area"]
        self.f = f
        self.xc = self.m.centroids()
        self.u = self.ex.u(self.xc[:, 0], self.xc[:, 1])
        self.umax = float(np.abs(self.u).max())
        self.dist = self.g.dist(self.xc[:, 0], self.xc[:, 1])
        self.cut = np.array([c["cut"] for c in self.m.cells])
        self.area = np.array([c["area"] for c in self.m.cells])

    def rhs(self, form):
        return self.f0 if form == "C0" else self.f

    def masks(self):
        d, cut = self.dist, self.cut
        return {"切られたセル": cut, "近傍": (~cut) & (d <= NEAR), "内部": d > NEAR, "遠": d > FAR}

    def solve(self, form, draws=0, seed=0, rtol=None):
        """(phi, res, info, [phi of each draw]); draws: right-side additions of 1e-15 max|rhs| (the floor)."""
        f = self.rhs(form)
        m = self.m
        rng = np.random.default_rng(seed)
        full = [np.r_[np.zeros(m.nF), 1e-15 * np.abs(f).max() * rng.standard_normal(m.nP), 0.0] for _ in range(draws)]
        sform = "M" if form == "M" else "C1"            # (C0) = (C1)'s solve with the integral right side
        perts = [q[m.nF:m.nF + m.nP] for q in full] if form == "M" else full
        if draws:
            base, pert, info = SB._solve(m, f, self.ex, sform, perts, rtol)
        else:
            base, info = SB._solve(m, f, self.ex, sform, (), rtol)
            pert = []
        self.pert_res = [float(p[2]) for p in pert]      # the draws' true residuals
        self.pert_gmres = (info.get("gmres_perturbs") if isinstance(info, dict) and form == "M" else None) if pert else []
        return base[0], base[2], (info.get("gmres") if isinstance(info, dict) else None), [p[0] for p in pert]

    # -- the readings
    def far3(self, phi):
        """(R1a, R1b, R1c) on [遠] (E v137-1.0 1)."""
        e = phi - self.u
        inner, far = self.dist > NEAR, self.dist > FAR
        ea = e - e[inner].mean()
        eb = e - e[far].mean()
        return (float(np.abs(ea[far]).max() / self.umax), float(np.abs(eb[far]).max() / self.umax),
                float((e[far].max() - e[far].min()) / self.umax))

    def regs(self, phi):
        """D's regions, the constant by [内部]'s mean (R1a's)."""
        e = phi - self.u
        e = e - e[self.dist > NEAR].mean()
        a = np.abs(e) / self.umax
        return {k: (float(a[mk].max()) if mk.any() else None) for k, mk in self.masks().items()}

    def profile(self, phi, kmax=KMAX):
        e = phi - self.u
        a = np.abs(e - e[self.dist > NEAR].mean()) / self.umax
        k = np.floor(self.dist * self.n + 1e-9).astype(int)
        return [float(a[(~self.cut) & (k == j)].max()) if ((~self.cut) & (k == j)).any() else None for j in range(kmax + 1)]

    def kt_apply(self, phi):
        """K_T phi without the matrix (D's script; = TL.K_T_dense(m) @ phi)."""
        import scipy.sparse as sp
        import scipy.sparse.linalg as spl
        m = self.m
        D, M = m.operators()
        D, M = sp.csr_matrix(D), sp.csr_matrix(M)
        blks, _ = TL.blocks(m)
        inb = np.zeros(m.nF, bool)
        for (_, _, dofs, _) in blks:
            inb[dofs] = True
        rest = np.flatnonzero(~inb)
        g = D.T @ phi
        F = np.zeros(m.nF)
        F[rest] = spl.spsolve(M[rest][:, rest].tocsc(), g[rest])
        diag = M.diagonal()
        for (_, _, dofs, per) in blks:
            T = TL.checked_system(len(dofs), m.h, per)[2]
            bb = 1.0 / (T.T @ diag[dofs])
            F[dofs] = T @ (bb * (T.T @ g[dofs]))
        return D @ F

    def k_apply(self, phi):
        import scipy.sparse as sp
        import scipy.sparse.linalg as spl
        D, M = self.m.operators()
        D, M = sp.csr_matrix(D), sp.csr_matrix(M)
        return D @ spl.spsolve(M.tocsc(), D.T @ phi)

    def resid(self, form):
        """rho = K u* + rhs per sub-cell (/ area / max|rhs / area|); with its sum and the right side's sums."""
        kp = self.kt_apply(self.u) if form == "M" else self.k_apply(self.u)
        rhs = self.rhs(form)
        smax = float(np.abs(self.f / self.area).max())
        rho = (kp + rhs) / self.area / smax
        return rho, float((kp + rhs).sum()), float(rhs.sum()), float(np.abs(rhs).sum())

    def uncut_max(self, form):
        rho, srho, srhs, sabs = self.resid(form)
        a = np.where(~self.cut, np.abs(rho), 0.0)
        j = int(np.argmax(a))
        return {"max": float(a[j]), "cells_from_interface": float(self.dist[j] * self.n),
                "sum_rho": srho, "sum_rhs": srhs, "sum_abs_rhs": sabs}


def slope(e1, e2, n1, n2):
    return math.log(e1 / e2) / math.log(n2 / n1)


def last2(vals, ns=NS):
    """The last two pairs' slopes (stage 1's S1.slopes)."""
    return S1.slopes(list(vals), list(ns))


# ---------------------------------------------------------------- one case (arm x grid): a CaseStore record
def one(form, q):
    n = 16 * q
    t0 = time.time()
    gr = Grid(n)
    t1 = time.time()
    last = q == QS[-1]
    phi, res, gm, pert = gr.solve(form, draws=DRAWS if last else 0)
    t2 = time.time()
    rec = {"form": form, "q": q, "n": n, "frac_6.25q": frac_phase(q), "nP": int(gr.m.nP), "far_count": int((gr.dist > FAR).sum()),
           "far_fraction": float((gr.dist > FAR).mean()), "dist_max": float(gr.dist.max()),
           "R1": list(gr.far3(phi)), "regs": gr.regs(phi), "profile": gr.profile(phi), "res": res, "gmres": gm}
    f = gr.rhs(form)
    rec["rk"] = SB.rk_ratio(f)
    rec["subtracted"] = SB.subtracted(f, gr.m.nP)
    rec["subtracted_over_max_rhs"] = float(rec["subtracted"] / np.abs(f).max())
    rec["resid"] = gr.uncut_max(form)
    rec["pert_res"] = list(gr.pert_res)
    rec["pert_gmres"] = gr.pert_gmres
    if last:
        fl = [max(abs(a - b) for a, b in zip(gr.far3(p), rec["R1"])) for p in pert]
        per_r = [max(abs(gr.far3(p)[i] - rec["R1"][i]) for p in pert) for i in range(3)]
        rec["floor"] = per_r
        rec["floor_max"] = max(fl)
    rec["invalid"] = solve_invalid(rec)
    t3 = time.time()
    rec["seconds"] = {"build": t1 - t0, "solve": t2 - t1, "read": t3 - t2}
    rec["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return rec


RES_FRAC = 0.1                                 # E v137-1.2 (c) / F #145 7492154348: res <= 1/10 of min(R1a, R1b, R1c)


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def solve_invalid(rec, form=None, q=None):
    """E v137-1.2 row 1b, one case (arm `form`, grid `q`): the reasons [] = none.
    (a) (M): the GMRES end mark missing or flag != 0; (b) res missing / not finite, or R1a/b/c not finite;
    (c) on the last three grids: res > RES_FRAC x min(R1a, R1b, R1c); (d) the draws (the last grid): (M) each draw's
    flag missing / != 0, every arm each draw's res missing / not finite (no size line on the draws' res)."""
    form = rec.get("form", form)
    q = rec.get("q", q)
    out = []
    if form == "M":
        g = rec.get("gmres")
        if not isinstance(g, dict) or "flag" not in g:
            out.append("(a) flag missing")
        elif g["flag"] != 0:
            out.append("(a) flag=%s" % g["flag"])
    r1 = rec.get("R1")
    r1_ok = isinstance(r1, list) and len(r1) == 3 and all(_finite(x) for x in r1)
    if not _finite(rec.get("res")):
        out.append("(b) res missing / not finite")
    if not r1_ok:
        out.append("(b) R1 not finite")
    if r1_ok and _finite(rec.get("res")) and q in QS[-3:] and not (rec["res"] <= RES_FRAC * min(r1)):
        out.append("(c) res > %g x min(R1)" % RES_FRAC)
    if q == QS[-1]:
        pr = rec.get("pert_res")
        if not isinstance(pr, list) or len(pr) != DRAWS or not all(_finite(x) for x in pr):
            out.append("(d) draw res missing / not finite")
        if form == "M":
            pg = rec.get("pert_gmres")
            if not isinstance(pg, list) or len(pg) != DRAWS or any(not isinstance(x, dict) or x.get("flag", None) != 0 for x in pg):
                out.append("(d) draw flag missing / != 0")
    return out


def invalid_cases(recs):
    """{case name: reasons} over the 12 cases (row 1b); a missing case counts."""
    out = {}
    for k in keys():
        v = recs.get(k)
        why = solve_invalid(v, *k) if isinstance(v, dict) else ["no record"]
        if why:
            out[key_name(k)] = why
    return out


def solve_table(recs):
    """Row 1b's source table (E v137-1.2: always in the record): per case flag / res / R1 finite / draws."""
    out = {}
    for k in keys():
        v = recs.get(k) or {}
        g = v.get("gmres") if isinstance(v.get("gmres"), dict) else {}
        out[key_name(k)] = {"flag": g.get("flag"), "iterations": g.get("iterations"), "res": v.get("res"),
                            "R1_finite": bool(isinstance(v.get("R1"), list) and all(_finite(x) for x in v["R1"])),
                            "pert_res": v.get("pert_res"), "pert_flag": [x.get("flag") for x in (v.get("pert_gmres") or [])
                                                                         if isinstance(x, dict)]}
    return out


def keys():
    return [(f, q) for q in QS[::-1] for f in FORMS]


def key_name(k):
    return "%s_q%d" % k


# ---------------------------------------------------------------- tool rows (E v137-1.0 2; A's TA)
def tk1():
    """Stage 1's layout, c_m = 0, theta = 0, ratio 10, a = 1/4, N = 48: D's 98.1 values (relative TK1_REC_TOL) and
    stage 1b's own function (SB.one_grid) to TK1_SELF_TOL."""
    gr = Grid(48, new=False, cm=0.0, th=0.0)
    out = {"rec": {}, "self": {}}
    for form in ("M", "C0"):
        phi, res, _, _ = gr.solve(form)
        mine = SB._errs(gr.m, gr.g, gr.ex, gr.F, phi, np.zeros(gr.m.nF), res)
        if form == "M":
            ref = SB.one_grid(48, CFG, A_PH, RATIO, "M")
        else:
            ref = S1.errors_one_grid(48, CFG, A_PH, RATIO)
        for rg in ("際セル", "内部"):
            out["rec"]["%s|%s" % (form, rg)] = abs(mine[("Q1", rg)][0] / TK1_REC[(form, rg)] - 1.0)
        for rg in ("際セル", "近傍", "内部", "全"):
            out["self"]["%s|%s" % (form, rg)] = abs(mine[("Q1", rg)][0] / ref[("Q1", rg)][0] - 1.0)
    out["ok"] = bool(max(out["rec"].values()) <= TK1_REC_TOL and max(out["self"].values()) <= TK1_SELF_TOL)
    return out


def tk2(seed=1):
    g = geo_new()
    ex = ExactMean(g)
    rng = np.random.default_rng(seed)
    nrm = np.array([g.p, g.q]) / math.hypot(g.p, g.q)
    xs, ys = rng.uniform(0, 1, 400), rng.uniform(0, 1, 400)
    scale = float(np.abs(ex.u(xs, ys)).max())
    fscale = float(max(np.abs(c).max() for c in ex.flux(xs, ys, beta_of(g, g.psi(xs, ys)))))
    ju = jf = 0.0
    for lev in (g.xi0, g.xi1):
        w = rng.uniform(-1, 1, 50)
        x0 = (lev * g.p - g.q * w) / (g.p ** 2 + g.q ** 2)
        y0 = (lev * g.q + g.p * w) / (g.p ** 2 + g.q ** 2)
        ep = 1e-9
        xa, ya, xb, yb = x0 - ep * nrm[0], y0 - ep * nrm[1], x0 + ep * nrm[0], y0 + ep * nrm[1]
        fa, fb = ex.flux(xa, ya, beta_of(g, g.psi(xa, ya))), ex.flux(xb, yb, beta_of(g, g.psi(xb, yb)))
        ju = max(ju, float(np.abs(ex.u(xa, ya) - ex.u(xb, yb)).max()) / scale)
        jf = max(jf, float(np.abs((fa[0] - fb[0]) * nrm[0] + (fa[1] - fb[1]) * nrm[1]).max()) / fscale)
    x, y = rng.uniform(0, 1, 200), rng.uniform(0, 1, 200)
    keep = g.dist(x, y) > 0.01
    x, y = x[keep], y[keep]
    be = beta_of(g, g.psi(x, y))
    d = 1e-4
    div = (ex.flux(x + d, y, be)[0] - ex.flux(x - d, y, be)[0] + ex.flux(x, y + d, be)[1] - ex.flux(x, y - d, be)[1]) / (2 * d)
    sv = source(g, ex, x, y, be)
    src = float(np.abs(div - sv).max() / np.abs(sv).max())
    return {"jump_u": ju, "jump_flux": jf, "source": src,
            "ok": bool(ju <= TK2_JUMP and jf <= TK2_JUMP and src <= TK2_SRC)}


def tk3(ns=NS):
    out = {}
    for n in ns:
        gr = Grid(n)
        out[str(n)] = {"far_fraction": float((gr.dist > FAR).mean()), "dist_max": float(gr.dist.max())}
    out["ok"] = bool(all(TK3_FRAC[0] <= v["far_fraction"] <= TK3_FRAC[1] and abs(v["dist_max"] - TK3_DMAX) <= TK3_DTOL
                         for v in out.values()))
    return out


def kt_dense_diff(n=48):
    """The matrix-free K_T phi against TL.K_T_dense(m) @ phi (relative)."""
    gr = Grid(n)
    K, _ = TL.K_T_dense(gr.m)
    kp = gr.kt_apply(gr.u)
    return float(np.abs(kp - K @ gr.u).max() / np.abs(kp).max())


def tk4(ns=NS):
    """r = |sum rhs| / sum|rhs|: (C0) <= TK4_C0, (M) / (C1) >= TK4_MC1 on every grid; the identity sum(rho) = sum(rhs)
    ((M): K_T's columns sum to 0) relative TK4_IDENT; and (A) the matrix-free K_T = TL.K_T_dense at N = 48."""
    out = {}
    for n in ns:
        gr = Grid(n)
        r = gr.uncut_max("M")
        out[str(n)] = {"r_C0": SB.rk_ratio(gr.f0), "r_M_C1": SB.rk_ratio(gr.f),
                       "identity": abs(r["sum_rho"] - r["sum_rhs"]) / r["sum_abs_rhs"]}
    out["kt_dense"] = kt_dense_diff()
    rows = [v for k, v in out.items() if k != "kt_dense"]
    out["ok"] = bool(all(v["r_C0"] <= TK4_C0 and v["r_M_C1"] >= TK4_MC1 and v["identity"] <= TK4_IDENT for v in rows)
                     and out["kt_dense"] <= 1e-9)
    return out


def structure(form, n=48):
    """Stage 1b's T3 rows (SB.structure's code) on the new problem."""
    g = geo_new()
    m = Mo.Mesh(n, g)
    if form == "M":
        K, D = TL.K_T_dense(m)
    else:
        K, D, _ = Mo.K_dense(m)
        D = D.toarray() if hasattr(D, "toarray") else np.asarray(D)
    w = np.linalg.eigvalsh(0.5 * (K + K.T))
    nK = float(np.abs(w).max())
    V = m.volumes()
    S = K / np.sqrt(np.outer(V, V))
    lam = np.clip(np.linalg.eigvalsh(0.5 * (S + S.T)), 0.0, None)
    return {"sym": float(np.abs(K - K.T).max() / nK), "min_eig": float(w[0] / nK), "null": S1.null_dim(K),
            "colsum": S1.conservation(D), "step": float((1.0 / (1.0 + lam / n)).max())}


def tk5():
    out = {f: structure(f) for f in ("M", "C1")}
    out["ok"] = bool(all(SB.structure_ok(out[f]) for f in ("M", "C1")))
    return out


def tk6():
    return SB.t1()


def tk7():
    e = [S1.errors_one_grid(n, CFG, A_PH, RATIO)[("Q1", "内部")][0] for n in (48, 80)]
    s = slope(e[0], e[1], 48, 80)
    return {"errors": e, "slope": s, "ok": bool(TK7_BAND[0] <= s <= TK7_BAND[1])}


def tk8():
    gr = Grid(48)
    phi = gr.solve("M")[0]
    a = gr.far3(phi)
    b = gr.far3(phi + TK8_ADD * gr.umax)
    d = [abs(x - y) for x, y in zip(a, b)]
    return {"diff": d, "ok": bool(max(d) <= TK8_TOL)}


def tk9_rows(gr, p_it, p_dir):
    """Per reading: the iterative - direct difference read the same way (R1a/b/c of the difference, over max|u|) and
    the reading's value (direct)."""
    d = p_it - p_dir
    far, inner = gr.dist > FAR, gr.dist > NEAR
    dd = (float(np.abs((d - d[inner].mean())[far]).max() / gr.umax), float(np.abs((d - d[far].mean())[far]).max() / gr.umax),
          float((d[far].max() - d[far].min()) / gr.umax))
    return {"R1a": (dd[0], gr.far3(p_dir)[0]), "R1b": (dd[1], gr.far3(p_dir)[1]), "R1c": (dd[2], gr.far3(p_dir)[2])}


def tk9(ns=TK9_NS):
    out = {}
    for n in ns:
        gr = Grid(n)
        (p1, _F1, r1), info = TL.solve_T(gr.m, gr.f, gr.ex, method="reduced")
        (p2, _F2, _r2), _ = TL.solve_T(gr.m, gr.f, gr.ex, border="pin")
        rows = tk9_rows(gr, p1, p2)
        out[str(n)] = {"rows": rows, "iterations": info["gmres"]["iterations"], "residual": r1,
                       "ok": bool(all(a <= TK9_FRAC * b for a, b in rows.values()))}
    out["ok"] = bool(all(v["ok"] for v in out.values()))
    return out


TK9B_Q = 17                                    # E v137-1.1 (#145 7485054351): a read grid (N = 272)
TK9B_LADDER = (1e-10, 1e-11, 1e-12)            # the stopping lines (the last = the run's TL.GMRES_RTOL)
TK9B_D1_FRAC = 0.1                             # D1 = |R(1e-11) - R(1e-12)| <= R(1e-12) / 10
TK9B_GROW = 2.0                                # and D1 <= 2 x D0 (D0 = |R(1e-10) - R(1e-11)|) ...
TK9B_TINY = 1e-3                               # ... or D1 <= R(1e-12) / 1000


def ladder_ok(R):
    """R: {reading: [R(1e-10), R(1e-11), R(1e-12)]} -> (ok, {reading: {"D0", "D1", "ok"}}) (E v137-1.1)."""
    rows = {}
    for k, (r0, r1, r2) in R.items():
        d0, d1 = abs(r0 - r1), abs(r1 - r2)
        ok = d1 <= TK9B_D1_FRAC * r2 and (d1 <= TK9B_GROW * d0 or d1 <= TK9B_TINY * r2)
        rows[k] = {"D0": d0, "D1": d1, "ok": bool(ok)}
    return bool(rows) and all(v["ok"] for v in rows.values()), rows


def tk9b(q=TK9B_Q):
    """E v137-1.1 (#145 7485054351, replacing v137-1.0's TK9 second half): the stop's effect on a read grid -- the
    (M) solve at the stopping lines TK9B_LADDER; R1a / R1b / R1c at each; ladder_ok. q = 25, 33: no ladder (the record
    keeps each case's gmres end mark / iterations / residual; "not checked" is written after reading)."""
    gr = Grid(16 * q)
    out = {"n": 16 * q, "ladder": []}
    R = {"R1a": [], "R1b": [], "R1c": []}
    for rt in TK9B_LADDER:
        phi, res, g, _ = gr.solve("M", rtol=rt)
        out["ladder"].append({"rtol": rt, "gmres": g, "res": res})
        for k, v in zip(("R1a", "R1b", "R1c"), gr.far3(phi)):
            R[k].append(v)
    out["R"] = R
    out["ok"], out["rows"] = ladder_ok(R)
    return out


def ta():
    """A's row: E's table (v137-1.0 0 (a), D's script) -- (M)'s R1a/b/c at N = 48, 80 -- within TA_TOL."""
    out = {}
    for n, ref in TA_REC.items():
        gr = Grid(n)
        got = gr.far3(gr.solve("M")[0])
        out[str(n)] = {"got": list(got), "rel": [abs(a / b - 1.0) for a, b in zip(got, ref)]}
    out["ok"] = bool(all(max(v["rel"]) <= TA_TOL for v in out.values()))
    return out


TOOL_ROWS = ("TK1", "TK2", "TK3", "TK4", "TK5", "TK6", "TK7", "TK8", "TK9", "TK9b", "TA")
_TOOL_FUNS = {"TK1": tk1, "TK2": tk2, "TK3": tk3, "TK4": tk4, "TK5": tk5, "TK6": tk6, "TK7": tk7, "TK8": tk8,
              "TK9": tk9, "TK9b": tk9b, "TA": ta}


def tools():
    out = {}
    for k in TOOL_ROWS:
        t0 = time.time()
        out[k] = _TOOL_FUNS[k]()
        print("TOOL %s ok=%s %.0fs" % (k, out[k]["ok"], time.time() - t0), flush=True)
    out["ok"] = bool(all(out[k]["ok"] for k in TOOL_ROWS))
    return out


# ---------------------------------------------------------------- the words (E v137-1.0 3)
def control_ok(recs):
    sl = {f: [last2([recs[(f, q)]["R1"][i] for q in QS]) for i in range(3)] for f in ("C0", "C1")}
    ok = all(CTRL_BAND[0] <= s <= CTRL_BAND[1] for f in sl for pair in sl[f] for s in pair)
    return bool(ok), sl


def m_slopes(recs):
    """(M)'s six slopes: R1a, R1b, R1c x the last two pairs."""
    return [s for i in range(3) for s in last2([recs[("M", q)]["R1"][i] for q in QS])]


def ratio_rows(recs):
    """(M) / (C0) on R1c at the last three grids, and each one's deviation from their geometric mean."""
    r = [recs[("M", q)]["R1"][2] / recs[("C0", q)]["R1"][2] for q in QS[-3:]]
    gm = math.exp(sum(math.log(x) for x in r) / len(r))
    return r, [x / gm - 1.0 for x in r]


SOLVE_WORD, SOLVE_ROW = "読まない（解きの終わりの印）", "1b"   # E v137-1.2: right after row 1 (tools, control), before row 2


def floor_used(recs):
    """Any read row (the last grid's R1a/b/c of the three arms) under 10 x its floor."""
    return bool(any(S1.under_floor(recs[(f, QS[-1])]["R1"][i], recs[(f, QS[-1])]["floor"][i])
                    for f in FORMS for i in range(3)))


def word_r1(tools_ok, recs):
    """The first row that holds (E v137-1.0 3), with an 'otherwise' row (no value / not finite)."""
    if not tools_ok:
        return "読まない（道具の行）", "1"
    try:
        c_ok, _ = control_ok(recs)
    except (ValueError, ZeroDivisionError, KeyError, TypeError):
        c_ok = None
    if c_ok is False:
        return "読まない（対照が 2 次に見えない）", "1"
    if invalid_cases(recs):                        # E v137-1.2 row 1b: right after row 1
        return SOLVE_WORD, SOLVE_ROW
    try:
        if c_ok is None:
            raise ValueError("control")
        sl = m_slopes(recs)
        _, dev = ratio_rows(recs)
    except (ValueError, ZeroDivisionError, KeyError, TypeError):
        return "読めない（値が無い）", "else"
    if not all(math.isfinite(s) for s in sl):
        return "読めない（値が無い）", "else"
    if floor_used(recs):
        return "確かめられない", "2"
    if all(s >= LINE_HI for s in sl):
        return "層の外でも内部の高次が保たれる", "3"
    in2 = [BAND_2[0] <= s <= BAND_2[1] for s in sl]
    if all(in2) and all(abs(d) <= RATIO_TOL for d in dev):
        return "層の外に 2 次の成分が残る（出所〔S1 か S3 か〕は、この問題では分けられない）", "4"
    if any(s < BAND_2[0] for s in sl):
        return "読めない（収束が遅い・止まる）", "5a"
    if any(BAND_2[1] < s < LINE_HI for s in sl):
        return "読めない", "5b"
    if any(s >= LINE_HI for s in sl):
        return "読めない（定数の取り方に依る）", "5c"
    return "読めない（格子に依る）", "5d"


def records(recs):
    """R-2 .. R-6 (no words) and the per-grid table."""
    out = {}
    out["R-2"] = {"err": [recs[("M", q)]["regs"]["内部"] for q in QS]}
    out["R-2"]["slopes"] = last2(out["R-2"]["err"])
    near = [recs[("M", q)]["regs"]["近傍"] / recs[("C0", q)]["regs"]["近傍"] for q in QS]
    peak = {}
    for f in FORMS:
        pk = []
        for q in QS:
            pr = recs[(f, q)]["profile"]
            j = max((i for i in range(len(pr)) if pr[i] is not None), key=lambda i: pr[i])
            pk.append({"cells": j, "height": pr[j]})
        peak[f] = {"peaks": pk, "height_slopes": last2([p["height"] for p in pk])}
    out["R-3"] = {"near_M_over_C0": near, "peak": peak}
    out["R-4"] = {f: [{k: recs[(f, q)]["resid"][k] for k in ("max", "cells_from_interface")} for q in QS] for f in FORMS}
    rk = {f: [recs[(f, q)]["rk"] for q in QS] for f in FORMS}
    out["R-5"] = {"rk": rk, "slopes": {f: last2(rk[f]) for f in ("M", "C1")},
                  "subtracted": {f: [recs[(f, q)]["subtracted"] for q in QS] for f in ("M", "C1")},
                  "subtracted_over_max_rhs": {f: [recs[(f, q)]["subtracted_over_max_rhs"] for q in QS] for f in ("M", "C1")}}
    out["R-6"] = [recs[("C1", q)]["R1"][0] / recs[("C0", q)]["R1"][0] for q in QS]
    return out


def _job(args):
    outdir, code, k = args
    from prototypes.runkit import CaseStore
    store = CaseStore(outdir, code, resume=True, settings={"QS": list(QS), "FORMS": list(FORMS)})
    name = key_name(k)
    if not store.has(name):
        store.put(name, one(*k))
    return name


def main(argv=None):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    from prototypes.runkit import CaseStore, code_sha
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--tools"]:
        t = tools()
        print("TOOLS " + " ".join("%s=%s" % (k, t[k]["ok"]) for k in TOOL_ROWS), flush=True)
        return 0 if t["ok"] else 1
    outdir, out = argv[0], argv[1]
    if os.path.exists(out):
        print("stage=stopped (output exists)", flush=True)
        return 2
    here = os.path.dirname(os.path.abspath(__file__))
    code = code_sha([os.path.join(here, x) for x in ("cond10.py", "stage1b.py", "stage1.py", "model.py", "tline.py")])
    settings = {"QS": list(QS), "FORMS": list(FORMS)}
    CaseStore(outdir, code, settings=settings)
    t0 = time.time()
    t = tools()
    print("TOOLS " + " ".join("%s=%s" % (k, t[k]["ok"]) for k in TOOL_ROWS), flush=True)
    rec = {"pred": PRED, "pred_source": PRED_SOURCE, "not_said": NOT_SAID, "d_head": D_HEAD, "tools": t,
           "grids": {"q": list(QS), "n": list(NS), "frac_6.25q": [frac_phase(q) for q in QS]},
           "note": "方式：切られたセルの帯は 2 次の形（CCD ではなく、CCD から導いた作用素でもない）。純相の内部は CCD から導いた線ごとの T"}
    if not t["ok"]:
        rec["words"] = {"R-1": "読まない（道具の行）", "row": "1"}
        json.dump(rec, open(out, "w"), ensure_ascii=False, default=float, indent=1)
        print("stage=stopped (tools)", flush=True)
        return 1
    print("stage=tools %.0fs" % (time.time() - t0), flush=True)
    workers = int(os.environ.get("WORKERS", "2"))
    jobs = [(outdir, code, k) for k in keys()]
    if workers <= 1:                               # in this process (the small end-to-end test)
        for a in jobs:
            print("run=%s %.0fs" % (_job(a), time.time() - t0), flush=True)
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            for name in ex.map(_job, jobs):
                print("run=%s %.0fs" % (name, time.time() - t0), flush=True)
    store = CaseStore(outdir, code, resume=True, settings=settings)
    got = store.load_all([key_name(k) for k in keys()])
    recs = {k: got[key_name(k)] for k in keys()}
    word, row = word_r1(t["ok"], recs)
    c_ok, c_sl = control_ok(recs)
    ratio, dev = ratio_rows(recs)
    rec.update(words={"R-1": word, "row": row, "row_1b": invalid_cases(recs)}, solve_table=solve_table(recs), control={"ok": c_ok, "slopes": c_sl}, m_slopes=m_slopes(recs),
               ratio_M_C0_R1c={"values": ratio, "deviation": dev}, floor_used=floor_used(recs), records=records(recs),
               cases={key_name(k): v for k, v in recs.items()}, read_back=store.read_back, seconds=time.time() - t0)
    json.dump(rec, open(out, "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
    print("WORDS " + json.dumps(rec["words"], ensure_ascii=False), flush=True)
    print("stage=done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
