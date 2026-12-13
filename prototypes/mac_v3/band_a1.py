"""#482 B 7674547001 (G2): the trial of form Ploc with D's case-A1 sub-intervals on the prototype's 12 cells -- E's (i)
lines (#482 7672995256 1 (イ)) with the cutting renamed "案 A1", nothing else changed. NOT CCD, NOT an operator derived
from CCD (the prototype's MAC / VOF, donor transport, the flat band of Y7's type).

Case A1 (D's #518 177.11, script design/checks/482_177s7_ploc_case_a.py ``delta_of`` / ``sp`` and 482_177 ``events`` /
``step_points``, 482_176 ``partition``; written here as there): within step k the sub-interval ends are the event times
(a band edge crosses a cell face) and, between them, the cuts that keep every control volume's mass within (1 + delta)
or 1 / (1 + delta) over one sub-interval, delta(C) = min(1, 4 C). The band rows: the cells whose fraction changes in the
step, +- 2 (band_c2's w = 2).

The prototype's quantities at a sub-interval end theta (in [0, 1] of step k): the band is flat and grid-aligned and moves
with U = (1, 0), so the volume fraction at the shift s = (k + theta) C (cells) is the column formula of band_c1.Band
(tool row G1: equal to the prototype's VOF at the step ends and at the eighths), the masses band_c1's face masses of it,
the sub-interval flux band_c1.Band.flux with C w_j (w_j = theta_{j+1} - theta_j). Form Ploc over a step with unequal
sub-intervals: band_c2.step_ploc with the 1/q weights replaced by w_j and band_c1.coef by coef_a1 (1 - W without
cancellation: C #617 7675484404) (tool row G2: with eighths it is band_c2.step_ploc to the line; G5: coef_a1 = coef where
coef has no cancellation, and finite where coef gives X = 0).
Usage: python -m prototypes.mac_v3.band_a1 --tools --dcode <D's design/checks at e2e87d7>
       python -m prototypes.mac_v3.band_a1 <out.json> --dcode <dir>
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from prototypes.mac_v3 import band_c1 as BC
from prototypes.mac_v3 import band_c2 as B2

W_BAND = 2
D_COMMIT = "e2e87d73b7c7c0ce869d67c0b775867eb395e1b4"     # D's definitions (482_177s7 delta_of / sp) at this head
# tool rows: #591's record (docs/figures/c2_band_ploc.json): the 12 cells of Ploc(8, 2), words and ratios (2 digits)
REC_591 = "docs/figures/c2_band_ploc.json"
REC_589 = "docs/figures/c1_band_forms.json"
DFILES = {"482_177_cross_check.py": "32a09c4f5ac467607016df140a90a4578fe3541010b04360ee24fabab48405a0",
          "482_176_next_time_form.py": "905031ee8230f8890728c885d07d0d0a6a985911ebe0ded29e6ff5e12b118928",
          "482_c_band_book_spec.py": "9472f8807e30dc4ae1e87012f739e402a765b5fe1fe7c89bedd3ac8c0d4d20ff"}
TOOL_LINES = {"G1": 1e-13, "G2": 1e-10, "G3": 1e-12, "G4": 0.005, "G5": 1e-8, "G6": 1e-12, "R2": 0.005}
# G4 (E 7674563702 (3)): D's model counts of case A1, max over the band positions 0 .. 6/7 (D's #518 177.11 cnt9: 2 digits)
D_COUNTS_A1 = {1e3: (4.75, 4.12, 3.81, 3.62)}       # R2: the ratios to 2 digits (|a - b| <= 0.005)
COUNT_LINE = 8.0                                            # E (イ) (iv): the mean sub-intervals per step <= 8


def delta_of(C):
    return min(1.0, 4.0 * C)


def events(C, a, k):
    """D's 482_177 events: the phases theta in (0, 1) of step k at which a band edge crosses a cell face."""
    p0, p1 = a + C * k, a + C * (k + 1)
    out, j = [], math.floor(p0 + 1e-12) + 1
    while j < p1 - 1e-12:
        out.append((j - p0) / (p1 - p0))
        j += 1
    return [t for t in out if 1e-12 < t < 1.0 - 1e-12]


def partition(m0, m1, delta):
    """D's 482_176 partition: no control volume's mass changes by more than (1 + delta) over one sub-interval."""
    dm = m1 - m0
    th, out = 0.0, [0.0]
    while th < 1.0 - 1e-14:
        m = m0 + th * dm
        up = np.where(dm > 0, delta * m / np.where(dm > 0, dm, 1.0), np.inf)
        dn = np.where(dm < 0, delta * m / ((1.0 + delta) * np.where(dm < 0, -dm, 1.0)), np.inf)
        step = float(min(up.min(), dn.min(), 1.0 - th))
        if 1.0 - th - step < 0.25 * step:
            step = 1.0 - th
        th = min(1.0, th + step)
        out.append(th)
    return np.array(out)


def frac_at(B, s):
    """The volume fraction of the flat band shifted by s cells (band_c1.Band's column formula)."""
    n, a = B.n, B.a
    i = np.arange(n)
    col = np.clip(np.minimum(i + 1.0, 3 * n / 8 + a + s) - np.maximum(i + 0.0, n / 8 + a + s), 0.0, 1.0)
    return col[:, None] * np.ones((1, n))


def mass_at(B, k, theta):
    return np.concatenate([x.ravel() for x in B.g.face_mass(frac_at(B, (k + theta) * B.C))])


def flux_w(B, ma, mb, w):
    """band_c1.Band.flux over a sub-interval of width w (the light interior's flux C w m0)."""
    saved = B.C
    try:
        B.C = saved * w
        return B.flux(0, ma, mb)
    finally:
        B.C = saved


def coef_a1(m0, m1, Fin, Fout):
    """band_c1.coef's W, X without cancellation (C #617 7675484404, E 7676608016; D 7676455946's V2). With f = F_in/m0,
    b = F_out/m0, d = f - b (= m1/m0 - 1 by the mass budget the fluxes are built from), r = 1 + d, L = log1p(d)/d:
    e^{-bL} = r^{-b/d}, and 1 - W = 1 - (1 - e^{-bL})/b = f (h + r q) / b with h = 1 - r L and q = (e^g - 1 - g)/f,
    g = -f L; so X = (1 - W)/F_in = (h + r q)/(b m0): no cancellation of the O(b) terms, finite as F_in -> 0 (the
    draining CV: used where d < 0). Where d >= 0 (filling) the terms of 1 - W = (1 - L) + (e^-x - 1 + x)/b, x = bL,
    have one sign: that form is used (the factored one cancels there when b << f). Series for small |d|, |g|, |x|. Limits: b -> 0: W = L, 1 - W = 1 - L; d -> 0: 1 - W = (e^-b - 1 + b)/b.
    m1 is not read (the budget gives it)."""
    f, b = Fin / m0, Fout / m0
    d = f - b
    r = 1.0 + d
    sd = np.abs(d) < 1e-3
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        dd = np.where(sd, 1.0, d)
        L = np.where(sd, 1.0 - d / 2 + d * d / 3 - d ** 3 / 4 + d ** 4 / 5, np.log1p(d) / dd)
        h = np.where(sd, -d / 2 + d * d / 6 - d ** 3 / 12 + d ** 4 / 20, 1.0 - r * L)
        one_m_L = np.where(sd, d / 2 - d * d / 3 + d ** 3 / 4 - d ** 4 / 5, (d - np.log1p(d)) / dd)
        g = -f * L
        sg = np.abs(g) < 1e-3
        ff = np.where(f > 0, f, 1.0)
        q = np.where(sg, f * L * L / 2 - f * f * L ** 3 / 6 + f ** 3 * L ** 4 / 24, (np.expm1(g) - g) / ff)
        bb = np.where(b > 1e-300, b, 1.0)
        X_main = (h + r * q) / (bb * m0)
        omw_d0 = np.where(np.abs(b) < 1e-3, b / 2 - b * b / 6 + b ** 3 / 24, (np.expm1(-b) + b) / bb)   # d = 0 exactly
        x = b * L                                            # the filling side (d >= 0): the sum of two terms of
        sx = np.abs(x) < 1e-3                                # one sign, 1 - W = (1 - L) + (e^-x - 1 + x)/b
        tail = np.where(sx, x * x / 2 - x ** 3 / 6 + x ** 4 / 24 - x ** 5 / 120, np.expm1(-x) + x) / bb
        omw_fill = one_m_L + np.where(b > 1e-300, tail, 0.0)
        fin = np.where(Fin > 0, Fin, 1.0)
        fill = d >= 0.0                                      # the draining side (d < 0): the factored form above
        omw = np.where(b <= 1e-300, one_m_L, np.where(d == 0.0, omw_d0,
                                                      np.where(fill, omw_fill, f * (h + r * q) / bb)))
        X = np.where(b <= 1e-300, one_m_L / fin, np.where(d == 0.0, omw_d0 / fin,
                                                         np.where(fill, omw_fill / fin, X_main)))
    return 1.0 - omw, X


def coef_exact(m0, m1, Fin, Fout, dps=60):
    """W, X of D 94.1 in mpmath (dps digits) from the given doubles (m1 by the mass budget), rounded (tool row G5)."""
    import mpmath as mp
    mp.mp.dps = dps
    W, X = np.empty(m0.size), np.empty(m0.size)
    for i in range(m0.size):
        a0, fi, fo = mp.mpf(m0[i]), mp.mpf(Fin[i]), mp.mpf(Fout[i])
        r = 1 + (fi - fo) / a0                                  # the same mass budget as coef_a1 (D's V2)
        L = mp.log(r) / (r - 1) if r != 1 else mp.mpf(1)
        b = fo / a0
        w = (1 - mp.exp(-b * L)) / b if b > 0 else L
        W[i], X[i] = float(w), float((1 - w) / fi) if fi > 0 else np.inf
    return W, X


def step_points_a1(B, k):
    knots = [0.0] + events(B.C, B.a, k) + [1.0]
    pts, d = [0.0], delta_of(B.C)
    for i in range(len(knots) - 1):
        ta, tb = knots[i], knots[i + 1]
        loc = partition(mass_at(B, k, ta), mass_at(B, k, tb), d)
        pts += [ta + (tb - ta) * x for x in loc[1:]]
    return np.array(pts)


REFINE_MAX = 8


def solve_balanced(K, R):
    """K x = R with the rows and columns scaled by their max |entry| (D_r K D_c y = D_r R, x = D_c y), one sparse LU,
    and iterative refinement (up to REFINE_MAX corrections, while the residual falls). C #617 7676511604: case A1's
    short sub-intervals at high density ratios make the step's system badly scaled; the plain LU left the uniform
    field's image - 1 at 1e-4 (rho 1e5, a = 0) -- the equations are unchanged, only the solve."""
    K = sp.csc_matrix(K)
    r_max = np.asarray(abs(K).max(axis=1).todense()).ravel()
    dr = sp.diags(1.0 / np.where(r_max > 0, r_max, 1.0))
    Kr = (dr @ K).tocsc()
    c_max = np.asarray(abs(Kr).max(axis=0).todense()).ravel()
    dc = sp.diags(1.0 / np.where(c_max > 0, c_max, 1.0))
    Ks = (Kr @ dc).tocsc()
    Rs = dr @ R
    lu = spla.splu(Ks)
    y = lu.solve(Rs)
    best = np.linalg.norm(Rs - Ks @ y)
    for _ in range(REFINE_MAX):
        dy = lu.solve(Rs - Ks @ y)
        y1 = y + dy
        r1 = np.linalg.norm(Rs - Ks @ y1)
        if not r1 < best:
            break
        y, best = y1, r1
    solve_balanced.last_res = float(best / max(np.linalg.norm(Rs), 1e-300))   # the scaled system's relative residual
    return dc @ y


def step_ploc_w(B, k, u0, ths, w=W_BAND):
    """band_c2.step_ploc with sub-interval ends ths (weights w_j = ths[j+1] - ths[j] in place of 1/q)."""
    S = B2.Sub(B, 1, w)
    rows = S.band_cells(k)
    D = B.D
    DB, Do = D[rows], D[~rows]
    Do = Do[:-1]
    q = len(ths) - 1
    ws = [float(ths[j + 1] - ths[j]) for j in range(q)]
    ms = [mass_at(B, k, t) for t in ths]
    Fs = [flux_w(B, ms[j], ms[j + 1], ws[j]) for j in range(q)]
    Fins = [B.Sup @ F for F in Fs]
    Fin_tot = sum(Fins)
    coefs = [coef_a1(ms[j], ms[j + 1], Fins[j], Fs[j]) for j in range(q)]
    nz, nb, no = u0.shape[0], DB.shape[0], Do.shape[0]
    sizes = [nz, no] + [nz, nb, nz, nb] * q
    nblk = len(sizes)
    V = lambda j: 2 + 4 * j            # noqa: E731
    MU = lambda j: 3 + 4 * j           # noqa: E731
    U = lambda j: 4 + 4 * j            # noqa: E731
    NU = lambda j: 5 + 4 * j           # noqa: E731
    blocks = [[None] * nblk for _ in range(nblk)]
    rhs = [np.zeros((sz,) + u0.shape[1:]) for sz in sizes]
    col = lambda x: BC._c(x, u0)                                    # noqa: E731
    diag = sp.diags
    for j in range(q):
        W, X = coefs[j]
        DoT_w = (Do.T * ws[j]).tocsr()
        blocks[V(j)][V(j)] = diag(1.0 / X)
        if nb:
            blocks[V(j)][MU(j)] = DB.T
        blocks[V(j)][0] = diag(-(1.0 - W) / X)
        blocks[V(j)][1] = DoT_w
        if j == 0:
            rhs[V(j)] = col(W / X) * u0
        else:
            blocks[V(j)][U(j - 1)] = diag(-W / X)
        if nb:
            blocks[MU(j)][V(j)] = DB
        blocks[U(j)][U(j)] = diag(ms[j + 1])
        if nb:
            blocks[U(j)][NU(j)] = DB.T
        if j == 0:
            rhs[U(j)] = col(ms[0]) * u0
        else:
            blocks[U(j)][U(j - 1)] = diag(-ms[j])
        blocks[U(j)][0] = diag(-Fins[j])
        blocks[U(j)][V(j)] = diag(Fs[j])
        blocks[U(j)][1] = DoT_w
        if nb:
            blocks[NU(j)][U(j)] = DB
    blocks[0][0] = diag(Fin_tot)
    for j in range(q):
        blocks[0][V(j)] = -(B.Sup @ diag(Fs[j]))
        blocks[1][V(j)] = (Do * ws[j]).tocsr()
    for a in range(nblk):
        if sizes[a] == 0:
            for b in range(nblk):
                blocks[a][b] = None
                blocks[b][a] = None
    keep = [a for a in range(nblk) if sizes[a] > 0]
    Kb = [[blocks[a][b] if blocks[a][b] is not None else (sp.csr_matrix((sizes[a], sizes[b])) if a == b else None)
           for b in keep] for a in keep]
    K = sp.bmat(Kb, format="csc")
    R = np.concatenate([rhs[a] for a in keep])
    x = solve_balanced(K, R)
    off = np.cumsum([0] + [sizes[a] for a in keep])
    pos = {a: (off[i], off[i + 1]) for i, a in enumerate(keep)}
    uq = x[pos[U(q - 1)][0]:pos[U(q - 1)][1]]
    res = solve_balanced.last_res           # the relative residual of the row / column scaled system (the unscaled one
    #                                         is not a measure here: its rows differ by many orders)
    return B.project(ms[q], uq), res, q


def march_a1(ratio, C, a, ic, cut="A1", n=BC.N):
    """cut: "A1" (D's case A1) or an int q (equal q sub-intervals: the tool rows)."""
    B = BC.Band(n, ratio, a, C)
    u = BC.init_pert(B, ic)
    n0 = float(np.linalg.norm(np.sqrt(B.m[0]) * u))
    worst, cnt = 0.0, 0
    for k in range(B.nc):
        ths = step_points_a1(B, k) if cut == "A1" else np.linspace(0.0, 1.0, int(cut) + 1)
        u, res, q = step_ploc_w(B, k, u, ths)
        worst, cnt = max(worst, res), cnt + q
    return np.sqrt(B.m[-1]) * u / n0, worst, cnt / B.nc


def cell(args):
    ratio, ic, a, cut = args
    xs = [march_a1(ratio, C, a, ic, cut) for C in BC.CS]
    d = [float(np.linalg.norm(xs[j][0] - xs[j + 1][0])) for j in range(len(BC.CS) - 1)]
    r1, r2 = d[0] / d[1], d[1] / d[2]
    return {"key": "%g_%s_%s" % (ratio, ic, "0" if a == 0 else "2/3"), "d": d, "r": [r1, r2],
            "gm": math.sqrt(r1 * r2), "word": BC.word(r1, r2, a, d), "solve_res": max(x[1] for x in xs),
            "subintervals": {"%g" % C: x[2] for C, x in zip(BC.CS, xs)}}


def cells(cut, workers=None):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    jobs = [(ratio, ic, a, cut) for ratio in BC.RATIOS for ic, a in BC.CELLS]
    workers = int(os.environ.get("A1_WORKERS", "12")) if workers is None else workers
    if workers <= 1:
        return {r["key"]: r for r in map(cell, jobs)}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        return {r["key"]: r for r in ex.map(cell, jobs)}


def a1_map(B, k, u):
    return step_ploc_w(B, k, u, step_points_a1(B, k))[0]


def hard(a, ratios=B2.HARD_RATIOS, C=0.25):
    """band_c2.hard's four quantities for form Ploc + A1 (norm - 1, mass, momentum, the uniform field's image - 1)."""
    out = {}
    BC.STEPS["_a1"] = a1_map
    try:
        for ratio in ratios:
            B = BC.Band(BC.N, ratio, a, C)
            m2 = BC.N * BC.N
            one = np.concatenate([np.ones(m2), np.zeros(m2)])
            x = BC.init_pert(B, "S")
            g = mom = unif = 0.0
            for k in range(B.nc):
                g = max(g, BC.one_step_norm(B, k, "_a1") - 1.0)
                x1 = a1_map(B, k, x)
                mom = max(mom, abs(float((B.m[k + 1][:m2] * x1[:m2]).sum() - (B.m[k][:m2] * x[:m2]).sum())) /
                          float((B.m[k][:m2] * np.abs(x[:m2])).sum()))
                unif = max(unif, float(np.abs(a1_map(B, k, one) - one).max()))
                x = x1
            dm = abs(float(B.m[-1].sum() - B.m[0].sum())) / float(B.m[0].sum())
            out["%g" % ratio] = {"growth_minus_1": g, "mass": dm, "momentum": mom, "uniform": unif,
                                 "line": B2.line(ratio)}
    finally:
        BC.STEPS.pop("_a1", None)
    return out


def hard_ok(rows):
    return all(v[q] <= v["line"] for v in rows.values() for q in ("growth_minus_1", "mass", "momentum", "uniform"))


# ---------------------------------------------------------------- tool rows
def tools(full=True, dcode=None):
    ok, info = {}, {}
    worst = 0.0                                            # G1: the column formula = the prototype's VOF masses
    for ratio, a, C in ((1e3, 0.0, 0.25), (1e3, BC.A23, 0.25), (10.0, BC.A23, 0.125)):
        B = BC.Band(BC.N, ratio, a, C)
        Bq = BC.Band(BC.N, ratio, a, C / 8)
        for k in range(B.nc):
            worst = max(worst, float(np.abs(mass_at(B, k, 0.0) - B.m[k]).max() / B.m[k].max()))
            for j in range(9):
                worst = max(worst, float(np.abs(mass_at(B, k, j / 8) - Bq.m[k * 8 + j]).max() / B.m[k].max()))
    ok["G1"], info["G1"] = worst <= TOOL_LINES["G1"], worst
    worst = 0.0                                            # G2: eighths = band_c2.step_ploc (q = 8, w = 2)
    for ratio, a in ((1e3, 0.0), (100.0, BC.A23)):
        B = BC.Band(BC.N, ratio, a, 0.25)
        S = B2.Sub(B, 8, W_BAND)
        u = BC.init_pert(B, "L")
        for k in range(B.nc):
            v1 = B2.step_ploc(S, k, u)
            v2, _, _ = step_ploc_w(B, k, u, np.linspace(0.0, 1.0, 9))
            worst = max(worst, float(np.abs(v1 - v2).max() / max(np.abs(v1).max(), 1e-300)))
            u = v1
    ok["G2"], info["G2"] = worst <= TOOL_LINES["G2"], worst
    if dcode:                                              # G3: the cut points = D's 482_177 step_points on D's model
        import hashlib
        import importlib.util
        bad = [f for f, h in DFILES.items()
               if hashlib.sha256(open(os.path.join(dcode, f), "rb").read()).hexdigest() != h]
        if bad:
            ok["G3"], info["G3"] = False, {"sha_mismatch": bad}
        else:
            saved = list(sys.path)            # D's modules load more files lazily (get_a -> pc()) and put the design
            try:                              # checkout first on sys.path: restored after ALL the D calls, else the
                sys.path[:0] = [dcode, os.path.dirname(os.path.dirname(dcode))]   # spawned workers import the
                spec = importlib.util.spec_from_file_location("d482_177", os.path.join(dcode, "482_177_cross_check.py"))
                M = importlib.util.module_from_spec(spec)                         # checkout's old `prototypes`
                spec.loader.exec_module(M)
                worst, n_steps = 0.0, 0
                for ratio in (10.0, 1e3):
                    for a in (0.0, BC.A23):
                        for C in (0.25, 0.125, 0.0625):
                            B, BD = BC.Band(BC.N, ratio, a, C), M.get_a(ratio, C, a)
                            for k in range(B.nc):
                                t1, t2 = step_points_a1(B, k), M.step_points(BD, k, "A", delta_of(C))
                                worst = max(worst, float(np.abs(t1 - t2).max()) if len(t1) == len(t2) else np.inf)
                                n_steps += 1
            finally:
                sys.path[:] = saved
            ok["G3"], info["G3"] = worst <= TOOL_LINES["G3"], {"max_diff": worst, "steps": n_steps}
    else:
        ok["G3"], info["G3"] = False, "--dcode が無い"
    worst5 = 0.0                                           # G5: coef_a1 = mpmath 60 digits (C #617 7676511604 (2)),
    for ratio, a in ((1e6, 0.0), (1e6, BC.A23), (1e4, BC.A23)):   # every sub-interval, every 7th CV with F_in > 0
        B = BC.Band(BC.N, ratio, a, 0.25)
        for k in range(2):
            ths = step_points_a1(B, k)
            ms = [mass_at(B, k, t) for t in ths]
            for j in range(len(ths) - 1):
                F = flux_w(B, ms[j], ms[j + 1], ths[j + 1] - ths[j])
                Fin = B.Sup @ F
                pos = np.nonzero(Fin > 0)[0][::7]          # every 7th CV with inflow (the exact sum is slow)
                Wa, Xa = coef_a1(ms[j][pos], ms[j + 1][pos], Fin[pos], F[pos])
                We, Xe = coef_exact(ms[j][pos], ms[j + 1][pos], Fin[pos], F[pos])
                worst5 = max(worst5, float(np.max(np.abs(Xa - Xe) / np.abs(Xe))), float(np.max(np.abs(Wa - We) / np.abs(We))))
    ok["G5"], info["G5"] = worst5 <= TOOL_LINES["G5"], worst5
    B = BC.Band(BC.N, 1.0, BC.A23, 0.25)                   # G6 (E 7676608016): the unequal weights' known answer --
    u = BC.init_pert(B, "L")                               # density ratio 1: the coefficients do not change in time,
    v1 = step_ploc_w(B, 1, u, np.array([0.0, 1.0]))[0]     # so any cut gives the same step
    d6 = max(float(np.abs(step_ploc_w(B, 1, u, t)[0] - v1).max() / np.abs(v1).max())
             for t in (np.array([0.0, 0.3, 1.0]), np.array([0.0, 0.1, 0.25, 0.7, 1.0]), np.linspace(0.0, 1.0, 9)))
    ok["G6"], info["G6"] = d6 <= TOOL_LINES["G6"], d6
    B = BC.Band(BC.N, 1e6, 0.0, 0.25)                      # G7 (C 7675484404, E): the case that fell -- rho 1e6, a = 0,
    ths = step_points_a1(B, 0)                             # the first step (18 sub-intervals): finite, its residual
    v7, res7, q7 = step_ploc_w(B, 0, BC.init_pert(B, "L"), ths)
    ok["G7"] = bool(np.all(np.isfinite(v7)))             # E: finite, and the residual recorded (no line on it: the
    #                                                        scaled residual stays ~3e-6 at rho 1e6; the hard rows read
    #                                                        the step's effect on the uniform field against the line)
    info["G7"] = {"subintervals": q7, "first_width": float(ths[1]), "residual": res7}
    got4 = {}                                              # G4: the mean count per step, max over a = j/7
    for ratio, want in D_COUNTS_A1.items():
        vals = []
        for C in BC.CS:
            best = 0.0
            for j in range(7):
                B = BC.Band(BC.N, ratio, j / 7, C)
                best = max(best, sum(len(step_points_a1(B, k)) - 1 for k in range(B.nc)) / B.nc)
            vals.append(best)
        got4["%g" % ratio] = vals
        ok["G4"] = all(abs(round(v, 2) - w) <= TOOL_LINES["G4"] for v, w in zip(vals, want))
    info["G4"] = {"got": got4, "D": {"%g" % k: v for k, v in D_COUNTS_A1.items()}}
    if full:                                               # R591 / R589: the base and control reproduced
        rec = json.load(open(REC_591))
        got = cells(8)
        diff = max(abs(got[k]["r"][i] - rec["cells"][k]["r"][i]) for k in got for i in (0, 1))
        same = all(got[k]["word"] == rec["cells"][k]["word"] for k in got)
        ok["R591"], info["R591"] = bool(same and diff <= TOOL_LINES["R2"]), {"max_ratio_diff": diff, "words_same": same}
        rec = json.load(open(REC_589))                     # R589: form P and (A1m), the words (5, 2, 5) and ratios
        rows = BC.cell_rows(("P", "A1m"))
        keyf = lambda k: "%g_%s_%s_%s" % (k[0], k[1], "0" if k[2] == 0 else "2/3", k[3])   # noqa: E731
        diff = max(abs(v["r"][i] - rec["cells"][keyf(k)]["r"][i]) for k, v in rows.items() for i in (0, 1))
        same = all(v["word"] == rec["cells"][keyf(k)]["word"] for k, v in rows.items())
        cnt = {f: BC.counts(rows, f) for f in ("P", "A1m")}
        ok["R589"] = bool(same and diff <= TOOL_LINES["R2"] and cnt == {"P": (5, 2, 5), "A1m": (5, 2, 5)})
        info["R589"] = {"max_ratio_diff": diff, "words_same": same, "counts": cnt}
    return ok, info


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    dcode = argv[argv.index("--dcode") + 1] if "--dcode" in argv else None
    if argv[:1] == ["--tools"]:
        ok, info = tools(True, dcode)
        print("TOOLS " + " ".join("%s=%s" % kv for kv in ok.items()), flush=True)
        print("TOOLS-INFO " + json.dumps(info, ensure_ascii=False, default=str), flush=True)
        return 0 if all(ok.values()) else 1
    out = argv[0]
    if os.path.exists(out):
        print("stage=stopped (output exists)", flush=True)
        return 2
    t0 = time.time()
    ok, info = tools(True, dcode)
    print("TOOLS " + " ".join("%s=%s" % kv for kv in ok.items()), flush=True)
    rec = {"tools": ok, "tools_info": info, "d_commit": D_COMMIT, "count_line": COUNT_LINE,
           "spec": "#482 E 7672995256 の 1 (イ)（切り方の名を「案 A1」に読み替えたまま）・B 7674547001",
           "note": "試作の MAC・VOF・提供側の輸送の帯。CCD ではなく、CCD から導いた作用素でもない。案 A1 の採用・G2 の成立ではない"}
    if not all(ok.values()):
        json.dump(rec, open(out, "w"), ensure_ascii=False, indent=1, default=float)
        print("stage=stopped (tools)", flush=True)
        return 1
    hb = {("0" if a == 0 else "2/3"): hard(a) for a in (0.0, BC.A23)}
    rec["hard"] = hb
    print("stage=hard %.0fs" % (time.time() - t0), flush=True)
    cs = cells("A1")
    rec["cells"] = cs
    ws = [v["word"] for v in cs.values()]
    hit, unread = sum(w == "当たり" for w in ws), sum(w.startswith("読めない") for w in ws)
    a0_hits = sum(v["word"] == "当たり" for k, v in cs.items() if k.endswith("_0"))
    a23_scatter = sum(v["word"] == "読めない（位相で散る）" for k, v in cs.items() if k.endswith("_2/3"))
    mean_cnt = max(c for v in cs.values() for c in v["subintervals"].values())
    rec591 = json.load(open(REC_591))
    a0_hits_591 = sum(v["word"] == "当たり" for k, v in rec591["cells"].items() if k.endswith("_0"))
    stops = {"(i) 堅い行": not all(hard_ok(v) for v in hb.values()), "(ii) a = 0 の当たりが等分 8 個より少ない": a0_hits < a0_hits_591,
             "(iii) a = 2/3 で「読めない（位相で散る）」": a23_scatter > 0, "(iv) 小区間の数の平均 > 8": mean_cnt > COUNT_LINE}
    rec["summary"] = {"counts": [hit, unread, len(ws) - hit - unread], "a0_hits": a0_hits, "a0_hits_591": a0_hits_591,
                      "max_mean_subintervals": mean_cnt, "stops": stops,
                      "word": "成立" if hit == len(ws) and not any(stops.values()) else "成立しない"}
    rec["cost"] = {k: {"%g" % C: {"global_pressure": 2 / C, "local_band_systems": 2 * v["subintervals"]["%g" % C] / C}
                       for C in BC.CS} for k, v in cs.items()}
    rec["seconds"] = time.time() - t0
    json.dump(rec, open(out, "w"), ensure_ascii=False, indent=1, sort_keys=True, default=float)
    print("SUMMARY " + json.dumps(rec["summary"], ensure_ascii=False), flush=True)
    print("stage=done %.0fs" % rec["seconds"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
