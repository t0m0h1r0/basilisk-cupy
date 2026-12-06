"""#145 G6, plan A' stage 1 (F; D's #518 74, head 86e1c14): the static minimal model of the cut-cell form with
per-phase sub-cells -- tool rows Z-1..Z-8 (+ sparse = dense), the readings H1..H10, D's predictions copied BEFORE the
run (D's text and A's reading apart).

THE PROBLEM RUN (record line 1): SCALAR DIFFUSION, div(beta grad u) = s, periodic, fixed grid, still straight
interfaces, no transport. A result here is NOT a pressure-projection result (D 74.9).
The scheme (method identity): "the cut cells split by the interface segment into per-phase sub-cells, a flux and a
scalar per sub-cell, the adjoint pair whose face-flux mass is built exact on constant fields" (D 74 (a)): a 2nd-order
form, NOT CCD and not derived from CCD. The interior here is the 2-point flux (T = I); the line-wise T (CCD-derived)
of D's 74.6 needs a 2-D definition of its weights that D's text does not give (H8: not read; asked of D).
Spec (E): v1.3 (lines 1.8 / 3.8 / 1 + 1e-10) + the 2-D items E fixes before the run (SPEC_2D: the grids, the regions
of sub-cells, the condition-number line); the run stops while SPEC_2D_FIXED is False.
Environment (B #145 7452585259): numpy 2.5.5 and scipy 1.18.1 in A's own venv; sparse direct solve only (splu).
Runs: the cases (configuration x phase x ratio, + H9's gamma rows) over a process pool (WORKERS, default 4; BLAS
threads 1); opt-in resume: --resume <dir> keeps one JSON per finished case, keyed by the SHA-256 of model.py and
stage1.py (a case written by other code is not read); the record says how many cases were read back.
Usage: python -m prototypes.cutcell2d.stage1 <out.json> [--tools | --resume <dir>]
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

from prototypes.cutcell2d import model as Mo

VERSIONS = {"numpy": "2.5.5", "scipy": "1.18.1"}
SPEC_2D_FIXED = False                         # E: the 2-D grids, regions and the condition-number line
SPEC_QS = (9, 17, 25, 33)                     # provisional (E): N = 16 q; the intercept sets match (Z-6)
SPEC_PHASES = (1 / 8, 1 / 4, 3 / 8, 1 / 2)
SPEC_RATIOS = (1.0, 10.0, 1e3, 0.1, 1e-3)
CONFIGS = ((1, 2), (1, 0))                    # oblique and the control
DELTA = 1.0 / 16
LINE_NEAR, LINE_STAB = 1.8, 1e-10
COND_LINE = None                              # E fixes (H6): the slope of log cond(K)/cond(K_ref) against log r
N_STRUCT = 32                                 # the dense structure rows (H1-H3, Z-3, Z-7, Z-8)

PRED_SOURCE = "D：#518 74 節（head 86e1c14）・F の #145（段 1）。A：その読み（この台本の行）"
PRED = {
    "H1": {"D": "74.6 H1：`K` の対称（1e-12）、半正定値、零空間の次元 1。成り立つ。堅い（証明）",
           "A": "N = 32 の全ての組で ‖K − Kᵀ‖/‖K‖ ≤ 1e-12、最小の固有値 ≥ −1e-12 ‖K‖、|λ| ≤ 1e-10 ‖K‖ の数が 1"},
    "H2": {"D": "74.6 H2：保存（列の和）、一様な流れの運動量（`F_eᵀM F_e` と `Σρ|P|` の差）、射影での運動量の変化。丸め。堅い（証明）",
           "A": "D の列の和の最大 ＝ 0（整数）。(F_eᵀMF_e − Σρ|P|)/Σρ|P| ≤ 1e-12（e = x・y）。射影の前後の運動量の差 ÷ 運動量の大きさ ≤ 1e-12"},
    "H3": {"D": "74.6 H3：粘性の読みの 1 段のノルム・冪（内積 V）、射影の `M` での増幅。1 以下（丸め）。堅い（証明）",
           "A": "後ろ向き Euler・台形（τ = h）の V での固有値の倍率の最大 ≤ 1 + 1e-10（冪は 200 乗まで）、射影の M のノルム ≤ 1 + 1e-10"},
    "H4": {"D": "74.6 H4：界面の近くの解の傾き（部分セルの値。際・近傍・全、最後の 2 対）2（≥ 1.8）。斜め・全ての比・位相。"
                "読み（整合は証明、次数は見込み）",
           "A": "(1, 2) の全ての位相・比で、[際セル]・[近傍]・[全] の L∞ と局所 L2（版 1.3）の最後の 2 対の傾きが両方 ≥ 1.8（床は版 1.3）"},
    "H5": {"D": "74.6 H5：流束（面ごと。切られた面は相ごと）の傾き。1 以上（際）。内部 2。読み",
           "A": "流束の密度の誤差（L∞）の最後の 2 対の傾き：際（切られたセルの辺）≥ 1、内部（界面から 1/16 より遠い面）≥ 1.8"},
    "H6": {"D": "74.6 H6：条件数の、比への依り方（ε_min を固定して）。比の 1 乗（傾き 0.8〜1.2）。2 乗（1.8 以上）なら打ち切りの (c)",
           "A": "Z-3 の cond(K)（零空間を除く 2 ノルム）の log 対 log 比の傾き（比 1e3 → 1e6）。線は E が流す前に固定"},
    "H7a": {"D": "74.6 H7a：(α) `K` の 2 ノルムの条件数の、ε への依り方（比を固定。Z-7）。帯・角とも、依らない（傾き −0.2〜0.2）",
            "A": "Z-7 の log cond(K) 対 log ε の傾き（ε = 1e-3 → 1e-4）が [−0.2, 0.2]（記録）"},
    "H7b": {"D": "74.6 H7b：(γ) `V⁻¹K` の最大の固有値の、ε への依り方。帯・角とも −1 乗（面積の割合に対して）。"
                 "薄い側が β の大きい相の時だけ、比と掛け算（`r/ε`）",
            "A": "Z-7 の log λmax(V⁻¹K) 対 log（面積の割合の最小）の傾き（最後の 2 点）が [−1.2, −0.8]（記録）"},
    "H7c": {"D": "74.6 H7c：(β) 対角で割った `K` の条件数。ε にも比にも依らない（基準の 2 倍以内）",
            "A": "Z-7 の全ての組で cond(D_K^{−1/2} K D_K^{−1/2}) ÷ 基準の同じ量 ≤ 2（記録）"},
    "H7d": {"D": "74.6 H7d：`M` の最小の固有値（γ は標準）。ε に依らない（`O(1/β_max)`）。ε とともに 0 に近づくなら、74.7 節の幾何の読みが誤り",
            "A": "Z-7（γ 標準）の λmin(M) × β_max が、ε の列で 0.5 倍〜2 倍の内（記録）"},
    "H8": {"D": "74.6 H8：M1（内部。線ごとの `T` の時）2（比 ≠ 1）、4（比 1）。読み（合否に入れない）",
           "A": "読まない：2 次元の線ごとの T の重み（1 次元の b = 1/(TᵀR) に当たる物）が D の本文に無い。D に問う"},
    "H9": {"D": "74.6 H9：`γ_P` を 2 倍・1/2 倍にした時の H4 の傾き。変わらない（± 0.1）",
           "A": "(1, 2)・位相 1/4・比 10 と 1e3 で、γ を 2 倍・1/2 倍にした H4 の傾きと標準の差 ≤ 0.1"},
    "H10": {"D": "74.6 H10：圧力の読みの、際の流束（速度）の傾き。1（0.7〜1.4）：2 には届かない見込み（74.9 節）。読み（記録）",
            "A": "H5 の際の傾きを、射影の読みの量として並べて書く（記録。この本は拡散：射影の成立とは書かない）"},
}


# ---------------------------------------------------------------- geometry of the runs
def geo(cfg, a, r, n=None):
    p, q = cfg
    return Mo.Geo(p, q, (4 + a) / 16.0, (12 + a) / 16.0, r)


def intercepts(n, g, digits=9):
    """The set of the interface's crossing positions (fraction of h) on the grid lines, both families (Z-6)."""
    h = 1.0 / n
    out = set()
    for i in range(n):
        for fam in ("x", "y"):
            if fam == "x" and g.q != 0:                        # x = i h: y from psi = c
                for c in g.cuts(g.psi(i * h, 0.0), g.psi(i * h, 1.0)):
                    out.add(("x", round(((c - g.p * i * h) / g.q / h) % 1.0, digits)))
            if fam == "y" and g.p != 0:                        # y = i h: x from psi = c
                for c in g.cuts(g.psi(0.0, i * h), g.psi(1.0, i * h)):
                    out.add(("y", round(((c - g.q * i * h) / g.p / h) % 1.0, digits)))
    return out


def phases_match(ns, g_of_n):
    sets = [intercepts(n, g_of_n(n)) for n in ns]
    return all(s == sets[0] for s in sets[1:]), [sorted(s) for s in sets]


# ---------------------------------------------------------------- tool rows
def z1(n=32, r=10.0):
    """Z-1: aligned (1, 0), rectangular sub-cells: the uniform flow's momentum, the projection's M energy and momentum,
    the singular values of M*^-1/2 P* G^-1/2 on constant fields (every sub-cell)."""
    g = Mo.Geo(1, 0, (4 + 0.3) / 16, (12 + 0.6) / 16, r)
    m = Mo.Mesh(n, g)
    out = {"momentum": uniform_momentum(m), "projection": projection_checks(m)}
    sv = []
    for c in m.cells:
        MP, N, R = m.M_P(c)
        rho = 1.0 / c["beta"]
        Pst = rho * R.T                                         # momentum of the flux field (2 x k)
        G = N.T @ MP @ N                                        # the constant fields' Gram (2 x 2)
        A = (Pst @ N) / math.sqrt(rho * c["area"])
        w, U = np.linalg.eigh(G)
        sv += list(np.linalg.svd(A @ U @ np.diag(w ** -0.5) @ U.T, compute_uv=False))
    out["sv_dev"] = float(np.max(np.abs(np.array(sv) - 1.0)))
    out["ok"] = (out["momentum"] <= 1e-12 and out["projection"]["energy_up"] <= 1e-12
                 and out["projection"]["momentum"] <= 1e-12 and out["sv_dev"] <= 1e-12)
    return out


def uniform_momentum(m):
    """max over e = x, y of |F_e^T M F_e - sum rho |P|| / sum rho |P| (F_e = the uniform field's fluxes)."""
    D, M = m.operators(dense=True)
    out = 0.0
    rho = np.array([1.0 / c["beta"] for c in m.cells])
    tot = float(rho @ m.volumes())
    for e in ((1.0, 0.0), (0.0, 1.0)):
        Fe = np.array([math.hypot(b[0] - a[0], b[1] - a[1]) * (e[0] * ov[0] + e[1] * ov[1]) for (a, b, ov) in m.dof_seg])
        out = max(out, abs(Fe @ M @ Fe - tot) / tot)
    return float(out)


def projection_checks(m, seed=0):
    """Pi = I - M^-1 D^T K^+ D on a random U: the M energy may not grow; the uniform fields' momentum F_e^T M U is kept."""
    D, M = m.operators(dense=True)
    K = D @ np.linalg.solve(M, D.T)
    U = np.random.default_rng(seed).standard_normal(m.nF)
    PU = U - np.linalg.solve(M, D.T @ (np.linalg.pinv(K, rcond=1e-12, hermitian=True) @ (D @ U)))
    E0, E1 = U @ M @ U, PU @ M @ PU
    mom = 0.0
    for e in ((1.0, 0.0), (0.0, 1.0)):
        Fe = np.array([math.hypot(b[0] - a[0], b[1] - a[1]) * (e[0] * ov[0] + e[1] * ov[1]) for (a, b, ov) in m.dof_seg])
        mom = max(mom, abs(Fe @ M @ (PU - U)) / math.sqrt(abs(Fe @ M @ Fe) * E0))
    return {"energy_up": float(max(0.0, (E1 - E0) / E0)), "momentum": float(mom)}


def z2(n=16, gfacs=(1.0, 2.0, 0.5), ratios=(10.0, 1e3)):
    """Z-2: a piecewise linear solution (one line, both slopes) satisfies the discrete flux equation (1e-10)."""
    worst = 0.0
    for (p, q, c) in ((1, 2, 1.37), (1, 0, 0.537)):
        for r in ratios:
            for gf in gfacs:
                worst = max(worst, _pl_residual(n, p, q, c, r, gf))
    return {"worst": worst, "ok": worst <= 1e-10}


def _pl_residual(n, p, q, c, r, gfac):
    g = Mo.Geo(p, q, 0, 0, r, levels=c)
    m = Mo.Mesh(n, g, gfac)
    gn = math.hypot(p, q)
    nv = np.array([p, q]) / gn
    sv = np.array([-nv[1], nv[0]])
    Fn, T = 0.7, -0.4
    x0 = np.array([0.5, 0.5])
    x0 = x0 + (c - g.psi(*x0)) / gn * nv

    def grad(pl):
        return (Fn / (r if pl else 1.0)) * nv + T * sv

    class Ex:
        def flux(self, X, Y, beta):
            pl = g.psi(X, Y) > c
            Gp, Gm = grad(True) * r, grad(False)
            return np.where(pl, Gp[0], Gm[0]), np.where(pl, Gp[1], Gm[1])
    F, f = Mo.exact_fluxes(m, Ex())
    phi = np.array([2.0 + grad(g.psi(*x) > c) @ (np.array(x) - x0) for x in m.centroids()])
    D, M = m.operators(dense=True)
    res = M @ F + D.T @ phi
    ok = np.ones(m.nF, bool)
    for cc in m.cells:
        i, j = cc["cell"]
        if i in (0, n - 1) or j in (0, n - 1):
            for e in cc["edges"]:
                ok[e[0]] = False
    return float(np.abs(res[ok]).max() / np.abs(F).max())


def cond_K(K, null=1):
    w = np.linalg.eigvalsh(0.5 * (K + K.T))
    return float(w[-1] / w[null])


def eps_min(m):
    return float(min(c["area"] for c in m.cells) * m.n * m.n)


def z3(n=N_STRUCT, a=0.25, ratios=(1.0, 10.0, 1e2, 1e3, 1e4, 1e5, 1e6)):
    """Z-3: cond(K) / cond(K_ref) against the ratio, (1, 2), eps_min printed."""
    rows = []
    for r in ratios:
        g = geo((1, 2), a, r)
        m = Mo.Mesh(n, g)
        cK, cR = cond_K(Mo.K_dense(m)[0]), cond_K(Mo.K_reference(n, g))
        rows.append({"r": r, "cond": cK, "cond_ref": cR, "over_ref": cK / cR, "eps_min": eps_min(m)})
    sl = math.log(rows[-1]["cond"] / rows[-4]["cond"]) / math.log(rows[-1]["r"] / rows[-4]["r"])
    return {"rows": rows, "slope_1e3_1e6": sl}


def z4(n=16, r=10.0):
    """Z-4: no cut cell (the lines on grid lines): the same matrix as the 2-point form (1e-12)."""
    g = Mo.Geo(1, 0, 4.0 / 16, 12.0 / 16, r)
    m = Mo.Mesh(n, g)
    K = Mo.K_dense(m)[0]
    d = float(np.abs(K - Mo.K_reference(n, g)).max() / np.abs(K).max())
    return {"cut": sum(c["cut"] for c in m.cells), "diff": d, "ok": d <= 1e-12 and not any(c["cut"] for c in m.cells)}


def conservation(D):
    """Field-independent: the largest column sum of D (each flux leaves one sub-cell and enters another)."""
    return float(np.abs(np.asarray(D.sum(axis=0))).max())


def z5(n=16):
    """Z-5: the ruler reads a known break (one row x 1.01) before it reads the form."""
    m = Mo.Mesh(n, geo((1, 2), 0.25, 10.0))
    D = m.operators(dense=True)[0]
    Db = D.copy()
    Db[5] *= 1.01
    return {"form": conservation(D), "broken": conservation(Db), "ok": conservation(D) == 0.0 and conservation(Db) > 1e-3}


def z6(cfgs=CONFIGS, phases=SPEC_PHASES):
    ns = [16 * q for q in SPEC_QS]
    out = {}
    for cfg in cfgs:
        for a in phases:
            out["%d%d_%g" % (cfg + (a,))] = phases_match(ns, lambda n: geo(cfg, a, 10.0))[0]
    return {"rows": out, "ok": all(out.values())}


def null_dim(K, tol=1e-10):
    w = np.linalg.eigvalsh(0.5 * (K + K.T))
    return int(np.sum(np.abs(w) <= tol * np.abs(w).max()))


def z8(n=16, r=10.0):
    """Z-8: the null space: 1 (the form), 2 (no interface flux), 0 (a value on part of a wall); gamma = 0: M singular."""
    g = geo((1, 2), 0.25, r)
    K1 = Mo.K_dense(Mo.Mesh(n, g))[0]
    K2 = Mo.K_dense(Mo.Mesh(n, g, drop_interface=True))[0]
    K3 = K1.copy()
    for P in range(3):                                         # three sub-cells tied to a given value (a wall part)
        K3[P, P] += 1.0
    m0 = Mo.Mesh(n, g, gfac=0.0, gfac_all=True)                # D 74.8: gamma = 0 on every sub-cell
    M0 = m0.operators(dense=True)[1]
    w = np.linalg.eigvalsh(M0)
    dims = {"form": null_dim(K1), "no_interface_flux": null_dim(K2), "wall_value": null_dim(K3)}
    w1 = np.linalg.eigvalsh(Mo.Mesh(n, g).operators(dense=True)[1])
    return {"dims": dims, "M_min_gamma0": float(w[0] / w[-1]), "M_min": float(w1[0] / w1[-1]),
            "ok": bool(dims == {"form": 1, "no_interface_flux": 2, "wall_value": 0} and w[0] <= 1e-12 * w[-1] < w1[0])}


def z_sparse_dense(n=16):
    """B's condition (iii): the sparse and the dense solves give the same answer (1e-12)."""
    g = geo((1, 2), 0.25, 10.0)
    m = Mo.Mesh(n, g)
    ex = Mo.Exact(g)
    f = Mo.exact_fluxes(m, ex)[1]
    if Mo.sp is None:
        return {"ok": False, "why": "scipy が無い"}
    phs = Mo.solve(m, f, ex)[0]
    sp_, Mo.sp = Mo.sp, None
    try:
        m2 = Mo.Mesh(n, g)
        phd = Mo.solve(m2, f, ex)[0]
    finally:
        Mo.sp = sp_
    d = float(np.abs(phs - phd).max() / np.abs(phd).max())
    return {"diff": d, "ok": d <= 1e-12}


def z7(n=N_STRUCT, eps=(0.5, 1e-1, 1e-2, 1e-3, 1e-4), ratios=(1.0, 10.0, 1e3, 1e6, 0.1, 1e-3, 1e-6),
       gfacs=(1.0, 2.0, 0.5)):
    """Z-7 (record): thin sub-cells -- (band) (1, 0) with the line eps h from a grid line (the thin part in phase +);
    (corner) (1, 2) with a grid point at distance eps h from the line. (alpha) cond(K), (beta) cond of the
    diagonally scaled K, (gamma) lambda_max(V^-1 K), lambda_min(M); and the reference's (beta)."""
    rows = []
    for kind in ("band", "corner"):
        for e in eps:
            for r in ratios:
                for gf in gfacs:
                    if kind == "band":
                        g = Mo.Geo(1, 0, (n // 4 + 1 - e) / n, (3 * n // 4 + 0.5) / n, r)
                    else:
                        g = Mo.Geo(1, 2, (n // 4 + e * math.sqrt(5)) / n, (3 * n // 4 + 0.5) / n, r)
                    m = Mo.Mesh(n, g, gf)
                    K, Dd, Md = Mo.K_dense(m)
                    dK = np.sqrt(np.diag(K))
                    Ks = K / np.outer(dK, dK)
                    V = m.volumes()
                    lam = np.linalg.eigvalsh(K / np.sqrt(np.outer(V, V)))
                    Kr = Mo.K_reference(n, g)
                    dR = np.sqrt(np.diag(Kr))
                    rows.append({"kind": kind, "eps": e, "r": r, "gfac": gf, "eps_min": eps_min(m),
                                 "alpha": cond_K(K), "beta": cond_K(Ks), "beta_ref": cond_K(Kr / np.outer(dR, dR)),
                                 "gamma": float(lam[-1]), "M_min": float(np.linalg.eigvalsh(Md)[0])})
    return rows


# ---------------------------------------------------------------- structure (H1-H3), dense, one grid
def structure(cfg, a, r, n=N_STRUCT):
    g = geo(cfg, a, r)
    m = Mo.Mesh(n, g)
    K, D, M = Mo.K_dense(m)
    nK = float(np.abs(np.linalg.eigvalsh(0.5 * (K + K.T))).max())
    w = np.linalg.eigvalsh(0.5 * (K + K.T))
    V = m.volumes()
    S = K / np.sqrt(np.outer(V, V))                            # V^-1/2 K V^-1/2: symmetric
    lam = np.clip(np.linalg.eigvalsh(0.5 * (S + S.T)), 0.0, None)
    tau = 1.0 / n
    r_be = 1.0 / (1.0 + tau * lam)
    r_tr = np.abs((1.0 - 0.5 * tau * lam) / (1.0 + 0.5 * tau * lam))
    rm = float(max(r_be.max(), r_tr.max()))
    return {"sym": float(np.abs(K - K.T).max() / nK), "min_eig": float(w[0] / nK), "null": null_dim(K),
            "colsum": conservation(D), "momentum": uniform_momentum(m), "projection": projection_checks(m),
            "step_max": rm, "step_pow": max(rm, rm ** 200), "eps_min": eps_min(m)}


def h123(rows):
    h1 = all(v["sym"] <= 1e-12 and v["min_eig"] >= -1e-12 and v["null"] == 1 for v in rows)
    h2 = all(v["colsum"] == 0.0 and v["momentum"] <= 1e-12 and v["projection"]["momentum"] <= 1e-12 for v in rows)
    h3 = all(v["step_pow"] <= 1 + LINE_STAB and v["projection"]["energy_up"] <= LINE_STAB for v in rows)
    return {"H1": "当たり" if h1 else "外れ", "H2": "当たり" if h2 else "外れ", "H3": "当たり" if h3 else "外れ"}


# ---------------------------------------------------------------- errors (H4, H5, H9)
def _errs(m, g, ex, F, phi, Fh, res):
    xc = m.centroids()
    u = ex.u(xc[:, 0], xc[:, 1])
    dist = g.dist(xc[:, 0], xc[:, 1])
    inner = dist > DELTA
    e = phi - u
    e = e - e[inner].mean()                                    # v1.4: the constant by the interior mean
    cut = np.array([c["cut"] for c in m.cells])
    regs = {"際セル": cut, "近傍": dist <= DELTA, "内部": inner, "全": np.ones(m.nP, bool)}
    S = float(np.sqrt(np.mean(u ** 2)))
    out = {"res": res}
    for k, msk in regs.items():
        if not msk.any():                                      # an empty region (no cut cell): not read
            out[("Q1", k)] = (None, None)
            continue
        out[("Q1", k)] = (float(np.abs(e[msk]).max() / np.abs(u).max()), float(np.sqrt(np.mean(e[msk] ** 2)) / S))
    L = np.array([math.hypot(b[0] - a_[0], b[1] - a_[1]) for (a_, b, ov) in m.dof_seg])
    ef = np.abs(Fh - F) / L
    scale = float(np.abs(F / L).max())
    cutdof = np.zeros(m.nF, bool)
    for c in m.cells:
        if c["cut"]:
            for d in c["edges"]:
                cutdof[d[0]] = True
    mids = np.array([((a_[0] + b[0]) / 2, (a_[1] + b[1]) / 2) for (a_, b, ov) in m.dof_seg])
    far = g.dist(mids[:, 0], mids[:, 1]) > DELTA
    out[("flux", "際")] = (float(ef[cutdof].max() / scale) if cutdof.any() else None, None)
    out[("flux", "内部")] = (float(ef[far].max() / scale) if far.any() else None, None)
    return out


def errors_one_grid(n, cfg, a, r, gfac=1.0, draws=0, seed=0):
    """The errors of one grid; with ``draws``: also those under right-side perturbations of 1e-15 max|f| (the
    sub-cell rows, the same factorisation) -- the measured floor."""
    g = geo(cfg, a, r)
    m = Mo.Mesh(n, g, gfac)
    ex = Mo.Exact(g)
    F, f = Mo.exact_fluxes(m, ex)
    rng = np.random.default_rng(seed)
    perts = [np.r_[np.zeros(m.nF), 1e-15 * np.abs(f).max() * rng.standard_normal(m.nP), 0.0] for _ in range(draws)]
    if draws:
        base, pert = Mo.solve(m, f, ex, perturbs=perts)
        return _errs(m, g, ex, F, *base), [_errs(m, g, ex, F, *x) for x in pert]
    return _errs(m, g, ex, F, *Mo.solve(m, f, ex))


def slopes(vals, ns):
    return [math.log(vals[i] / vals[i + 1]) / math.log(ns[i + 1] / ns[i]) for i in (len(ns) - 3, len(ns) - 2)]


def under_floor(err, fl):
    """v1.3: an error under 10 x the measured floor is not read."""
    return bool(err < 10 * fl)


def floor_of(base, pert):
    fl = {}
    for pe in pert:
        for k, v in base.items():
            if k != "res" and v[0] is not None:
                fl[k] = max(fl.get(k, 0.0), abs(pe[k][0] - v[0]))
    return fl


def read_case(cfg, a, r, gfac=1.0):
    ns = [16 * q for q in SPEC_QS]
    per = [errors_one_grid(n, cfg, a, r, gfac) for n in ns[:-1]]
    last, pert = errors_one_grid(ns[-1], cfg, a, r, gfac, draws=3)
    per.append(last)
    fl = floor_of(last, pert)
    rows = {}
    for k in per[0]:
        if k == "res":
            continue
        for ni, nm in ((0, "Linf"), (1, "L2v13")):
            vals = [p[k][ni] for p in per]
            if any(v is None for v in vals):
                continue
            rows["%s|%s|%s" % (k[0], k[1], nm)] = {"err": vals, "order": slopes(vals, ns),
                                                   "under_floor": under_floor(vals[-1], fl.get(k, 0.0)) if ni == 0 else None}
    return {"n": ns, "res_max": max(p["res"] for p in per), "rows": rows, "floor": {"%s|%s" % k: v for k, v in fl.items()}}


def word_h4(cases, line=LINE_NEAR):
    sel = [c["rows"].get("Q1|%s|%s" % (reg, nm)) for c in cases.values() for reg in ("際セル", "近傍", "全")
           for nm in ("Linf", "L2v13")]
    if any(x is None for x in sel):
        return "読めない（欠け）"
    if any(x["under_floor"] for x in sel):
        return "読めない（床）"
    return "当たり" if all(v >= line for x in sel for v in x["order"]) else "外れ"


def word_h5(cases):
    e = [c["rows"].get("flux|際|Linf") for c in cases.values()]
    i = [c["rows"].get("flux|内部|Linf") for c in cases.values()]
    if any(x is None for x in e + i):
        return "読めない（欠け）"
    if any(x["under_floor"] for x in e + i):
        return "読めない（床）"
    return "当たり" if all(v >= 1.0 for x in e for v in x["order"]) and all(v >= 1.8 for x in i for v in x["order"]) else "外れ"


def word_h9(base, alt, tol=0.1):
    ks = [k for k in base["rows"] if k.startswith("Q1|")]
    if any(k not in alt["rows"] for k in ks):
        return None, "読めない（欠け）"
    d = max(abs(u - v) for k in ks for u, v in zip(base["rows"][k]["order"], alt["rows"][k]["order"]))
    return d, ("当たり" if d <= tol else "外れ")


# ---------------------------------------------------------------- main
def code_hash():
    import hashlib
    import os
    h = hashlib.sha256()
    for f in ("model.py", "stage1.py"):
        h.update(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f), "rb").read())
    return h.hexdigest()


def _case_job(args):
    key, resume, ch = args
    import os
    cfg, a, r, gf = key
    p = None
    if resume:
        p = os.path.join(resume, "case_%d%d_%g_%g_%g.json" % (cfg + (a, r, gf)))
        if os.path.exists(p):
            j = json.load(open(p))
            if j.get("code") == ch:
                return key, j["case"], True
    c = read_case(cfg, a, r, gf)
    if p:
        json.dump({"code": ch, "case": c}, open(p + ".tmp", "w"))
        os.replace(p + ".tmp", p)
    print("case=%s done" % (key,), flush=True)
    return key, c, False


def run_cases(keys, resume=None, workers=4):
    from concurrent.futures import ProcessPoolExecutor
    import os
    ch = code_hash()
    if resume:
        os.makedirs(resume, exist_ok=True)
    big_first = sorted(keys, key=lambda k: -k[2])
    with ProcessPoolExecutor(workers) as ex:
        out = list(ex.map(_case_job, [(k, resume, ch) for k in big_first]))
    return {k: c for k, c, _ in out}, sum(1 for _, _, rd in out if rd)


def tools():
    t = {"Z1": z1(), "Z2": z2(), "Z4": z4(), "Z5": z5(), "Z6": z6(), "Z8": z8(), "sparse_dense": z_sparse_dense()}
    t["ok"] = all(v["ok"] for v in t.values())
    return t


def versions():
    import scipy
    return {"numpy": np.__version__, "scipy": scipy.__version__}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    rec = {"problem": "スカラーの拡散（div(β∇u) = s）。圧力の射影ではない（D 74.9）", "pred": PRED, "pred_source": PRED_SOURCE,
           "method": "切られたセルを界面の線分で相ごとの部分セルに分け、流束とスカラーを部分セルごとに持つ随伴の対の形"
                     "（2 次の形。CCD でも CCD から導いた作用素でもない。内部は 2 点の流束 T = I）",
           "spec": {"v1.3": True, "2d_fixed": SPEC_2D_FIXED, "qs": SPEC_QS, "cond_line": COND_LINE}}
    try:
        rec["versions"] = versions()
    except ImportError:
        rec["versions"] = {"numpy": np.__version__, "scipy": None}
    t = tools()
    rec["tools"] = t
    print("TOOLS " + " ".join("%s=%s" % (k, v["ok"]) for k, v in t.items() if isinstance(v, dict)) +
          " versions=%s" % rec["versions"], flush=True)
    stop = None
    if argv[1:] == ["--tools"]:
        stop = "stage=tools"
    elif rec["versions"] != VERSIONS:
        stop = "stage=stopped (versions %s)" % rec["versions"]
    elif not t["ok"]:
        stop = "stage=stopped (tools)"
    elif not SPEC_2D_FIXED or COND_LINE is None:
        stop = "stage=stopped (spec 2-D)"
    if stop:
        json.dump(rec, open(argv[0], "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
        print(stop, flush=True)
        return 0 if stop == "stage=tools" else 1
    rec["Z3"] = z3()
    rec["Z7"] = z7()
    st = [dict(structure(cfg, a, r), cfg=cfg, a=a, r=r) for cfg in CONFIGS for a in SPEC_PHASES for r in SPEC_RATIOS]
    rec["structure"] = st
    words = h123(st)
    import os
    resume = argv[2] if argv[1:2] == ["--resume"] else None
    keys = [(cfg, a, r, 1.0) for cfg in CONFIGS for a in SPEC_PHASES for r in SPEC_RATIOS]
    keys += [((1, 2), 0.25, r, gf) for r in (10.0, 1e3) for gf in (2.0, 0.5)]
    allc, nread = run_cases(keys, resume, int(os.environ.get("WORKERS", "4")))
    rec["resume"] = {"dir_given": bool(resume), "cases_read_back": nread, "code_sha256": code_hash()}
    cases = {k[:3]: v for k, v in allc.items() if k[3] == 1.0}
    rec["cases"] = {"%d%d_%g_%g" % (k[0] + (k[1], k[2])): v for k, v in cases.items()}
    obl = {k: v for k, v in cases.items() if k[0] == (1, 2)}
    words["H4"] = word_h4(obl)
    words["H4_control_10"] = word_h4({k: v for k, v in cases.items() if k[0] == (1, 0)})
    words["H5"] = word_h5(obl)
    h9 = {}
    for r in (10.0, 1e3):
        for gf in (2.0, 0.5):
            h9["%g_%g" % (r, gf)] = word_h9(cases[((1, 2), 0.25, r)], allc[((1, 2), 0.25, r, gf)])
    words["H9"] = "当たり" if all(v[1] == "当たり" for v in h9.values()) else "外れ"
    rec["H9_rows"] = h9
    sl = rec["Z3"]["slope_1e3_1e6"]
    words["H6"] = "当たり" if COND_LINE[0] <= sl <= COND_LINE[1] else "外れ"
    words["打ち切り_c"] = "当たる" if sl >= 1.8 else "当たらない"
    words["H8"] = "読まない（2 次元の線ごとの T が未定義）"
    words["H10"] = "記録（H5 の際の傾き）"
    rec["words"] = words
    json.dump(rec, open(argv[0], "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
    print("WORDS " + " ".join("%s=%s" % kv for kv in words.items()), flush=True)
    print("stage=done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
