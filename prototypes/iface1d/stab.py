"""#145 (B's decision after #547; F): two more columns on the same 1-D still-interface model (prototypes/iface1d), read
against D's prediction #518 55.5 (head 77dbef4; #145 D 7450301918), copied below BEFORE the run.

(i) stability / growth: L = the eliminated operator u -> mu u'' at the nodes (forms.eliminated, beta read as mu) divided
    by the node's density (for (b) the control volume's mean density); the mass inner product <v, w>_M = sum m_i v_i w_i
    h (m: the node / cv density); L* = M^-1 L^T M.
    S1 ||L 1|| / ||L||; S2 ||L - L*|| / ||L||; S3 max Re(lambda) / max|lambda|, max |Im(lambda)| / max|lambda|;
    S4 the mass-norm norms of one step R(tau L) and the largest over its powers (k <= 200), backward Euler and the
    trapezoid, tau = h; S5 cond(L) without the constant (sigma_max / sigma_{n-1}) against the grid, the slope over
    n = 80 -> 144 -> 208 (the last pair); S6 the cond against the ratio (r = 1 -> 1e3).
    Two families of ratios: viscosity mu_in / mu_out = r with rho = 1 ("mu"), density rho_in / rho_out = r with mu = 1
    ("rho"); r = 1, 10, 1e3; phases a = 1/4, 1/2 (3/4 is the mirror of 1/4 in this model: #547).
(ii) the viscosity-jump diffusion rho u_t = (mu u')' + s, [u] = 0, [mu u'] = 0:
    V1 steady: the discrete steady solution through L (the eliminated operator, bordered by the constant) against the
       direct solve of (P) with beta = mu (forms.solve_*): their difference over the error <= 1e-6.
    V2 unsteady, s fixed in time, backward Euler with dt = 1000 h for 200 steps: the end state against the steady
       discrete solution (both less their mass-weighted means) over the solution; read only where S3 <= 1e-9.
    V3 unsteady space orders: u = U(x) e^{-t} with mu U' = w (#547's manufactured solution), s = rho U' ... (see
       source()), the trapezoid, dt = h / 8, t in [0, 0.05]; the last two pairs over n = 16 q (q = 5, 9, 13, 17, 21);
       the tool row: the error with dt / 2 changes by <= 1/10 of the spatial error at the finest grid.
    V4 time orders: n = 144, dt = T / m, m = 16, 32, 64, 128, against m = 2048 on the same grid (T = 0.05).
    V5 s = 0, u0 = 1 + cos(2 pi x) + 0.3 sin(4 pi x), the trapezoid dt = h, 100 steps: |change of sum m u h| over
       sum m u h, against eps x cond(L).
    V7 = S4 over both families. V6 is not run (D: after a formula).
Usage: python -m prototypes.iface1d.stab <out.json>
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

from prototypes import opclass as OC
from prototypes.iface1d import forms as F
from prototypes.iface1d import run as R

EPS = 2.220446049250313e-16
FORMS = ("a", "b", "c")
RATIOS = (1.0, 10.0, 1e3)
PHASES = (0.25, 0.5)
QS = (5, 9, 13, 17, 21)

# D's prediction #518 55.5 (head 77dbef4; #145 D 7450301918), copied as given
PRED = {
    "S1": "丸め（≤ 1e-9）",
    "S2": {"a": ">= 1e-3", "b": "<= 1e-9", "c": ">= 1e-3"},
    "S3": {"a": "置けない", "b": "実部 <= 0・虚部 0（丸め）", "c": "置けない"},
    "S4": {"a": "置けない", "b": "<= 1（丸め）", "c": "置けない"},
    "S5": {"a": (2, 0.3), "b": (2, 0.3), "c": (2, 0.3)},
    "S6": {"a": "置けない", "b": (1, 0.1), "c": "置けない"},
    "V1": "差 ÷ 誤差 <= 1e-6",
    "V2": "丸め（(a)(c) は S3 が左半面の時だけ）",
    "V3": {"a": "置けない", "b": (2, 0.35), "c": "置けない"},
    "V4": {"a": "時間の形の次数（S3 が左半面の時だけ）", "b": (2, 0.2), "c": "時間の形の次数（S3 が左半面の時だけ）"},
    "V5": {"a": ">= 1e3 x eps x cond", "b": "<= 100 x eps x cond", "c": ">= 1e3 x eps x cond"},
    "V7": {"a": "置けない", "b": "<= 1", "c": "置けない"},
}
ROUND = 1e-9                                       # D's "丸め" in S1, S2 (b), S3 (b), S4 (b): relative, <= 1e-9


def densities(form, g, rho_in):
    """The node density (a, c) or the control volume's mean density (b)."""
    X1, X2 = g.X
    if form != "b":
        return np.where(g.inside, rho_in, 1.0)
    h = g.h
    out = np.empty(g.n)
    for i, x in enumerate(g.x):
        lo, hi = x - h / 2, x + h / 2
        inside = max(0.0, min(hi, X2) - max(lo, X1))
        out[i] = (inside * rho_in + (h - inside) * 1.0) / h
    return out


def operator(form, n, mu, rho, a):
    """(L, m, g, A, s) for the viscosity ratio mu and density ratio rho (the solve of (P) with beta = mu gives the rows)."""
    with OC.trace() as tr:
        s = R.solve(form, n, mu, a)
    g = s["g"]
    Op = F.eliminated(form, g, s["A"])
    m = densities(form, g, rho)
    return Op / m[:, None], m, g, s, OC.space_record(tr)


def mass_norm(B, m, h):
    w = np.sqrt(m * h)
    return float(np.linalg.norm(w[:, None] * B / w[None, :], 2))


def s_columns(form, n, mu, rho, a):
    L, m, g, s, rec = operator(form, n, mu, rho, a)
    h = g.h
    nL = float(np.linalg.norm(L, 2))
    Ls = (L.T * m[None, :]) / m[:, None]           # M^-1 L^T M
    ev = np.linalg.eigvals(L)
    sc = float(np.abs(ev).max())
    out = {"S1": float(np.linalg.norm(L @ np.ones(g.n)) / (nL * math.sqrt(g.n))),
           "S2": float(np.linalg.norm(L - Ls, 2) / nL),
           "S3_re": float(ev.real.max() / sc), "S3_im": float(np.abs(ev.imag).max() / sc)}
    I = np.eye(g.n)
    for name, Rm in (("BE", np.linalg.solve(I - h * L, I)),
                     ("TR", np.linalg.solve(I - 0.5 * h * L, I + 0.5 * h * L))):
        P, pmax = I.copy(), 0.0
        for _ in range(200):
            P = Rm @ P
            pmax = max(pmax, mass_norm(P, m, h))
        out["S4_" + name] = mass_norm(Rm, m, h)
        out["S4_" + name + "_powmax"] = pmax
    sv = np.linalg.svd(L, compute_uv=False)
    out["cond"] = float(sv[0] / sv[-2])
    out["space"] = rec["space_operator_class"]
    return out


# ---- (V) ------------------------------------------------------------------------------------------------------------
def _gauss_mean(fun, lo, hi, cuts, k=8):
    """The mean of fun over [lo, hi], split at the cuts inside (Gauss-Legendre, k points per piece)."""
    xs, ws = np.polynomial.legendre.leggauss(k)
    pts = [lo] + sorted(c for c in cuts if lo < c < hi) + [hi]
    tot = 0.0
    for p0, p1 in zip(pts[:-1], pts[1:]):
        x = 0.5 * (p1 - p0) * xs + 0.5 * (p1 + p0)
        tot += 0.5 * (p1 - p0) * float(np.sum(ws * fun(np.mod(x, 1.0))))
    return tot / (hi - lo)


def source_terms(form, g, mu, rho, a):
    """u = U(x) e^{-t}: rho u_t - (mu u')' = s = -(rho U + w') e^{-t}; per node (a, c) or the cv mean (b) of
    rho U + w' (times -e^{-t} at the time used). Returns (q, U at the nodes)."""
    ex = R.exact(mu, a)
    X1, X2 = ex["X"]
    rho_f = lambda x: np.where((x > X1) & (x < X2), rho, 1.0)     # noqa: E731
    k = 2 * math.pi * R.K
    if form != "b":
        q = rho_f(g.x) * ex["u"](g.x) + k * np.cos(k * g.x)
    else:
        q = np.array([_gauss_mean(lambda x: rho_f(x) * ex["u"](x), x - g.h / 2, x + g.h / 2, (X1, X2))
                      + (ex["w"](x + g.h / 2) - ex["w"](x - g.h / 2)) / g.h for x in g.x])
    return q, ex["u"](g.x)


def unsteady(form, n, mu, rho, a, T=0.05, m_steps=None, dt=None):
    """The trapezoid for m u_t = Op u + s(t), s = -q e^{-t} (per node / cv); u(0) = U. Returns the end state, U e^{-T}."""
    L, m, g, s, _ = operator(form, n, mu, rho, a)
    q, U = source_terms(form, g, mu, rho, a)
    if m_steps is None:
        m_steps = int(round(T / dt))
    dt = T / m_steps
    I = np.eye(g.n)
    Ai = np.linalg.inv(I - 0.5 * dt * L)
    B = I + 0.5 * dt * L
    u = U.copy()
    for k in range(m_steps):
        t0, t1 = k * dt, (k + 1) * dt
        u = Ai @ (B @ u - 0.5 * dt * (q / m) * (math.exp(-t0) + math.exp(-t1)))
    return u, U * math.exp(-T), g


def v_columns(form, mu, rho, a):
    out = {}
    # V1: steady through L (bordered) vs the direct (P) solve
    n = 144
    L, m, g, s, _ = operator(form, n, mu, rho, a)
    Op = L * m[:, None]
    ex = R.exact(mu, a)
    if form == "b":
        rhs = np.array([(ex["w"](x + g.h / 2) - ex["w"](x - g.h / 2)) / g.h for x in g.x])
    else:
        rhs = ex["f"](g.x)
    Bm = np.zeros((n + 1, n + 1))
    Bm[:n, :n] = Op
    Bm[:n, n] = 1.0
    Bm[n, 0] = 1.0
    sol = np.linalg.solve(Bm, np.r_[rhs, float(ex["u"](0.0))])[:n]
    step = {"a": 3, "c": 2, "b": 1}[form]
    direct = s["x"][:-1][0::step]
    err = float(s["u_err"].max())
    out["V1"] = float(np.abs(sol - direct).max() / max(err, 1e-300))
    # E 7450629193 minor 2: V1's floor -- the bordered system's condition number x eps x max|u|, over the error
    out["V1_floor"] = float(np.linalg.cond(Bm) * EPS * np.abs(sol).max() / max(err, 1e-300))
    # V2: s fixed in time, backward Euler with a long step to the steady state
    sv = s_columns(form, n, mu, rho, a)
    out["S3_re_here"] = sv["S3_re"]
    q = rhs / m
    u = np.cos(2 * np.pi * g.x)
    dtl = 1000 * g.h
    Ab = np.eye(n) - dtl * L
    for _ in range(200):
        u = np.linalg.solve(Ab, u - dtl * q)
    # E 7450629193 important 2: the long-time limit of m u_t = Op u - rhs drifts along the constant with the MASS m as
    # its column: the steady side is Op p + gamma m = rhs (not the unit column), pinned as sol
    Bp = Bm.copy()
    Bp[:n, n] = m
    p_ = np.linalg.solve(Bp, np.r_[rhs, float(ex["u"](0.0))])[:n]
    wmean = lambda v: float(np.sum(m * v) / np.sum(m))          # noqa: E731
    out["V2"] = float(np.abs((u - wmean(u)) - (p_ - wmean(p_))).max() / np.abs(p_).max())
    # V5: s = 0, the total
    u = 1 + np.cos(2 * np.pi * g.x) + 0.3 * np.sin(4 * np.pi * g.x)
    tot0 = float(np.sum(m * u) * g.h)
    I = np.eye(n)
    Tm = np.linalg.solve(I - 0.5 * g.h * L, I + 0.5 * g.h * L)
    for _ in range(100):
        u = Tm @ u
    out["V5"] = abs(float(np.sum(m * u) * g.h) - tot0) / abs(tot0)
    out["V5_cond"] = sv["cond"]
    return out


def v3_orders(form, mu, rho, a):
    errs, ns, dtck = {k: [] for k in ("際", "内部", "全")}, [], None
    for q in QS:
        n = 16 * q
        u, ue, g = unsteady(form, n, mu, rho, a, dt=(1.0 / n) / 8)
        Rg = R.regions(g)
        for k in errs:
            errs[k].append(float(np.abs(u - ue)[Rg[k]].max() / np.abs(ue).max()))
        ns.append(n)
        if q == QS[-1]:
            u2, _, _ = unsteady(form, n, mu, rho, a, dt=(1.0 / n) / 16)
            dtck = float(np.abs(u - u2).max() / np.abs(ue).max()) <= 0.1 * errs["全"][-1]
    return {"err": errs, "order": {k: R.orders(v, ns) for k, v in errs.items()}, "dt_tool": dtck}


REF_M = 2048                                      # V4's reference: >= 16 x the finest m read (E 7450629193 minor 1)
V4_MS = (16, 32, 64, 128)


def v4_stable(order):
    """V4's tool row (E 7450629193 important 1): the order is read only where it is stable in m (the last two
    differ by <= 0.2); otherwise the range is before the asymptote (the stiff part not damped by the trapezoid)."""
    return len(order) >= 2 and abs(order[-1] - order[-2]) <= 0.2


def v4_orders(form, mu, rho, a, n=144):
    ref, _, _ = unsteady(form, n, mu, rho, a, m_steps=REF_M)
    e = []
    for m_ in V4_MS:
        u, _, _ = unsteady(form, n, mu, rho, a, m_steps=m_)
        e.append(float(np.abs(u - ref).max() / np.abs(ref).max()))
    return {"err": e, "order": [math.log2(e[i] / e[i + 1]) for i in range(3)]}


# ---- the words -------------------------------------------------------------------------------------------------------
def make_words(rec):
    w = {}
    for f in FORMS:
        S = rec["S"][f]
        x = {}
        x["S1"] = "当たり" if all(v["S1"] <= ROUND for v in S.values()) else "外れ"
        if f == "b":
            x["S2"] = "当たり" if all(v["S2"] <= ROUND for v in S.values()) else "外れ"
            x["S3"] = "当たり" if all(v["S3_re"] <= ROUND and v["S3_im"] <= ROUND for v in S.values()) else "外れ"
            x["S4"] = "当たり" if all(v[k] <= 1 + ROUND for v in S.values()
                                      for k in ("S4_BE", "S4_TR", "S4_BE_powmax", "S4_TR_powmax")) else "外れ"
            sl = rec["S6"][f]
            x["S6"] = "当たり" if abs(sl - 1) <= 0.1 else "外れ"
        else:
            x["S2"] = "当たり" if all(v["S2"] >= 1e-3 for v in S.values()) else "外れ"
            x["S3"] = x["S4"] = x["S6"] = "記録だけ（置けない）"
        x["S5"] = "当たり" if all(abs(sl - 2) <= 0.3 for sl in rec["S5"][f].values()) else "外れ"
        V = rec["V"][f]
        v1 = []
        for v in V.values():
            if v["V1"] <= 1e-6:
                v1.append("当たり")
            elif "V1_floor" in v and v["V1"] <= 10 * v["V1_floor"]:
                v1.append("読めない")
            else:
                v1.append("外れ")
        x["V1"] = "外れ" if "外れ" in v1 else ("読めない（床：条件数 × 丸め）" if "読めない" in v1 else "当たり")
        left = {k: v["S3_re_here"] <= ROUND for k, v in V.items()}
        v2 = [v["V2"] <= 1e-9 for k, v in V.items() if f == "b" or left[k]]
        x["V2"] = ("確かめられない（S3 が左半面の組が無い）" if not v2 else ("当たり" if all(v2) else "外れ"))
        if f == "b":
            o3 = rec["V3"][f]
            if not all(o["dt_tool"] for o in o3.values()):
                x["V3"] = "読めない（Δt の道具の行）"
            else:
                x["V3"] = "当たり" if all(v is not None and abs(v - 2) <= 0.35 for o in o3.values()
                                          for reg in o["order"].values() for v in reg) else "外れ"
            if not all(v4_stable(o["order"]) for o in rec["V4"][f].values()):
                x["V4"] = "読めない（道具の行：次数が m で安定しない）"
            else:
                x["V4"] = "当たり" if all(abs(v - 2) <= 0.2 for o in rec["V4"][f].values() for v in o["order"]) else "外れ"
            x["V5"] = "当たり" if all(v["V5"] <= 100 * EPS * v["V5_cond"] for v in V.values()) else "外れ"
        else:
            x["V3"] = "記録だけ（置けない）"
            sel = [o for k, o in rec["V4"][f].items() if left.get(k, False)]
            ok = [abs(v - 2) <= 0.2 for o in sel for v in o["order"]]
            if not ok:
                x["V4"] = "確かめられない（S3 が左半面の組が無い）"
            elif not all(v4_stable(o["order"]) for o in sel):
                x["V4"] = "読めない（道具の行：次数が m で安定しない）"
            else:
                x["V4"] = "当たり" if all(ok) else "外れ"
            x["V5"] = "当たり" if all(v["V5"] >= 1e3 * EPS * v["V5_cond"] for k, v in V.items()
                                      if not k.startswith("mu1_rho1_")) else "外れ"
        w[f] = x
    return w


def cases():
    """(key, mu ratio, rho ratio, phase): the viscosity family (rho = 1) and the density family (mu = 1)."""
    out = []
    for a in PHASES:
        for r in RATIOS:
            out.append(("mu%g_rho1_%g" % (r, a), r, 1.0, a))
        for r in RATIOS[1:]:
            out.append(("mu1_rho%g_%g" % (r, a), 1.0, r, a))
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    rec = {"pred": PRED, "cases": cases()}
    rec["tools"] = R.tool_rows({})
    rec["S"] = {f: {k: s_columns(f, 144, mu, rho, a) for k, mu, rho, a in cases()} for f in FORMS}
    rec["S5"] = {}
    for f in FORMS:
        rec["S5"][f] = {}
        for k, mu, rho, a in cases():
            c = [s_columns(f, 16 * q, mu, rho, a)["cond"] for q in (5, 9, 13)]
            rec["S5"][f][k] = math.log(c[2] / c[1]) / math.log(13 / 9)
    rec["S6"] = {}
    for f in FORMS:
        c = [rec["S"][f]["mu%g_rho1_0.5" % r]["cond"] for r in (1.0, 1e3)]
        rec["S6"][f] = math.log(c[1] / c[0]) / math.log(1e3)
    rec["V"] = {f: {k: v_columns(f, mu, rho, a) for k, mu, rho, a in cases()} for f in FORMS}
    sel = [c for c in cases() if c[3] == 0.5]
    rec["V3"] = {f: {k: v3_orders(f, mu, rho, a) for k, mu, rho, a in sel} for f in FORMS}
    rec["V4"] = {f: {k: v4_orders(f, mu, rho, a) for k, mu, rho, a in sel} for f in FORMS}
    rec["words"] = make_words(rec)
    with open(argv[0], "w") as fh:
        json.dump(rec, fh, ensure_ascii=False, default=float, indent=1, sort_keys=True)
    print("stage=done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
