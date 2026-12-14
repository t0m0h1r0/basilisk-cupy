"""#631 (B 7689420953 4 2, corrected 7689448822; E's lines 7689460570 (2) and 7689466641): one step of case A1's Ploc
in the prototype (band_a1.step_ploc_w's system K x = R; fixed MAC, VOF, donor transport; NOT CCD, not an operator
derived from CCD) solved by the design of #518 sec. 96.1 (D's 482_131_split_cost.py) instead of one sparse LU:
  unknowns   c (the inflow value per velocity CV, n_z) and p (the pressure outside the band, the rows of D_out);
  sweep      the q sub-intervals in order; per sub-interval two small band systems [diag d, D_B^T; D_B, 0] (the V
             system with d = 1 / X_j, the U system with d = m_{j+1}), each reduced to D_B diag(1/d) D_B^T (n_b rows):
             2 q small solves per sweep; the sweep is affine in (c, p);
  closure    diag(F_in) c - sum_j S_up diag(F_j) V_j = 0 and sum_j w_j D_out V_j = 0 (the step system's first two rows);
  GMRES      left preconditioned, no restart, zero start (own Arnoldi, counting the matrix-vector products); the
             preconditioner: identity on c, the inverse of D_out diag(X_s) D_out^T on p (X_s the step's coefficient,
             band_a1.coef_a1 over the whole step, as D's `Xs`; one whole-grid pressure solve).
Stops when the scaled full system's relative residual |Rs - Ks y| / |Rs| <= 1e-10 (solve_balanced's row / column
scaling; checked each iteration from the full x the sweep rebuilds: one extra sweep per check, counted apart), at most
1000 products. Diagnosis only: band_a1.py is not changed; not an adoption of case A1."""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from prototypes.mac_v3 import band_a1 as A
from prototypes.mac_v3 import band_c1 as BC
from prototypes.mac_v3 import band_c2 as B2

RTOL, MAXIT, XLINE = 1e-10, 1000, 1e-8
CASES_N, CASES_C = (16, 32), (0.25, 0.125, 0.0625, 0.03125)
RATIO, IC = 1e3, "L"


# ---------------------------------------------------------------- the step system, as band_a1.step_ploc_w builds it
def assemble(B, k, u0, ths, w=A.W_BAND):
    """K, R and the pieces of band_a1.step_ploc_w (main, SHA-256 1ce7257f...), the assembly copied line for line."""
    S = B2.Sub(B, 1, w)
    rows = S.band_cells(k)
    D = B.D
    DB, Do = D[rows], D[~rows]
    Do = Do[:-1]
    q = len(ths) - 1
    ws = [float(ths[j + 1] - ths[j]) for j in range(q)]
    ms = [A.mass_at(B, k, t) for t in ths]
    Fs = [A.flux_w(B, ms[j], ms[j + 1], ws[j]) for j in range(q)]
    Fins = [B.Sup @ F for F in Fs]
    Fin_tot = sum(Fins)
    coefs = [A.coef_a1(ms[j], ms[j + 1], Fins[j], Fs[j]) for j in range(q)]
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
    off = np.cumsum([0] + [sizes[a] for a in keep])
    pos = {a: (off[i], off[i + 1]) for i, a in enumerate(keep)}
    parts = {"DB": DB.tocsr(), "Do": Do.tocsr(), "ws": ws, "ms": ms, "Fs": Fs, "Fins": Fins, "Fin_tot": Fin_tot,
             "coefs": coefs, "q": q, "nz": nz, "nb": nb, "no": no, "Sup": B.Sup, "pos": pos, "U_last": U(q - 1)}
    return K, R, parts


def scaling(K):
    """solve_balanced's row and column scales (dr, dc) of K."""
    K = sp.csc_matrix(K)
    r_max = np.asarray(abs(K).max(axis=1).todense()).ravel()
    dr = 1.0 / np.where(r_max > 0, r_max, 1.0)
    Kr = sp.diags(dr) @ K
    c_max = np.asarray(abs(Kr).max(axis=0).todense()).ravel()
    dc = 1.0 / np.where(c_max > 0, c_max, 1.0)
    return dr, dc


# ---------------------------------------------------------------- 96.1: the sweep and the closure
class Split:
    """The sweep over the q sub-intervals (2 q small band solves) and the closure's residual, affine in (c, p)."""

    def __init__(self, parts):
        self.p = parts
        DB = parts["DB"]
        self.small_factor = 0
        t0 = time.perf_counter()
        self.SV, self.SU = [], []
        for j in range(parts["q"]):
            W, X = parts["coefs"][j]
            self.SV.append(self._fac(X))                       # V system: d = 1 / X  -> D_B diag(X) D_B^T
            self.SU.append(self._fac(1.0 / parts["ms"][j + 1]))  # U system: d = m_{j+1} -> D_B diag(1/m) D_B^T
        Ws, Xs = A.coef_a1(parts["ms"][0], parts["ms"][-1], parts["Fin_tot"], sum(parts["Fs"]))
        Do = parts["Do"]
        self.P = spla.splu(sp.csc_matrix(Do @ sp.diags(Xs) @ Do.T))   # the preconditioner's p block (D's `Xs`)
        self.build_s = time.perf_counter() - t0
        self.n_small, self.small_s, self.n_prec = 0, 0.0, 0

    def _fac(self, dinv):
        DB = self.p["DB"]
        self.small_factor += 1
        if DB.shape[0] == 0:
            return (dinv, None)
        return (dinv, spla.splu(sp.csc_matrix(DB @ sp.diags(dinv) @ DB.T)))

    def small(self, fac, r):
        """[diag d, D_B^T; D_B, 0] [v; mu] = [r; 0] with diag(1/d) = dinv: mu = S^-1 D_B dinv r, v = dinv (r - D_B^T mu)."""
        t0 = time.perf_counter()
        dinv, lu = fac
        DB = self.p["DB"]
        if lu is None:
            v, mu = dinv * r, np.zeros(0)
        else:
            mu = lu.solve(DB @ (dinv * r))
            v = dinv * (r - DB.T @ mu)
        self.n_small += 1
        self.small_s += time.perf_counter() - t0
        return v, mu

    def sweep(self, c, pbar, u0):
        p = self.p
        DoT = p["Do"].T
        Uprev, blocks, r0, r1 = u0, [], p["Fin_tot"] * c, np.zeros(p["no"])
        for j in range(p["q"]):
            W, X = p["coefs"][j]
            wj = p["ws"][j]
            gp = wj * (DoT @ pbar)
            v, mu = self.small(self.SV[j], (1.0 - W) / X * c - gp + (W / X) * Uprev)
            u, nu = self.small(self.SU[j], p["ms"][j] * Uprev + p["Fins"][j] * c - p["Fs"][j] * v - gp)
            blocks += [v, mu, u, nu]
            r0 = r0 - p["Sup"] @ (p["Fs"][j] * v)
            r1 = r1 + wj * (p["Do"] @ v)
            Uprev = u
        return np.concatenate([r0, r1]), blocks

    def full_x(self, g, u0):
        nz = self.p["nz"]
        _, blocks = self.sweep(g[:nz], g[nz:], u0)
        return np.concatenate([g[:nz], g[nz:]] + [b for b in blocks if b.size])


def gmres(matvec, prec, b, resid, tol, maxit=MAXIT):
    """Left preconditioned GMRES, no restart, zero start; own Arnoldi (modified Gram-Schmidt). resid(x) gives the
    quantity the stop reads; stops at resid <= tol. Returns (x, n_products, reached, best) where x is the iterate of
    the smallest resid seen (past the formulation's floor the iterates degrade in floating point: #631 7690925294)."""
    r0 = prec(b)
    beta = float(np.linalg.norm(r0))
    n = b.size
    V = [r0 / beta]
    H = np.zeros((maxit + 1, maxit))
    best_x, best = np.zeros(n), math.inf
    for m in range(1, maxit + 1):
        w = prec(matvec(V[m - 1]))
        for i in range(m):
            H[i, m - 1] = V[i] @ w
            w = w - H[i, m - 1] * V[i]
        H[m, m - 1] = float(np.linalg.norm(w))
        e1 = np.zeros(m + 1)
        e1[0] = beta
        y = np.linalg.lstsq(H[:m + 1, :m], e1, rcond=None)[0]
        x = np.column_stack(V) @ y
        r = resid(x)
        if r < best:
            best_x, best = x, r
        if r <= tol:
            return x, m, True, r
        if H[m, m - 1] <= 1e-15 * beta:
            return best_x, m, False, best
        V.append(w / H[m, m - 1])
    return best_x, maxit, False, best


ADJUST = [
    # every variant tried before the cases ran, on the T-i1 step (N = 16, q = 14, rtol 1e-10, up to 700 products;
    # E 7689460570: all tried preconditioners are recorded, at most 3 adjustments)
    "初め：揃えない系の (c, p)、前処理の p の塊 +(D_外 X_s D_外^T)^-1：届かない（700 回、残り 5.2e-05、直接との差 1.7e-09）",
    "試し：揃えない系、前処理の p の塊 -(…)^-1（D の設計の符号）：届かない（700 回、残り 4.2e-05、差 1.4e-09）",
    "調整 1：E の線の『solve_balanced と同じ、行・列を揃えた系』で回す（閉じる式の行に dr、未知数に dc。揃えない系では、"
    "F_in の小さい行〔dr 1e6〕が軽く扱われる）、p の塊 -(…)^-1：届かない（700 回、残り 4.6e+03）",
    "調整 2（採用）：揃えた系、p の塊 +(D_外 X_s D_外^T)^-1 を揃えた変数に写す：40 回で残り 7.1e-11、差 3.3e-15。"
    "この試作のブロックの符号（帯の外の圧力の列は +w_j D_外^T）では、前処理の符号は正",
]


def solve_split(K, R, parts, u0, rtol=RTOL, maxit=MAXIT):
    """The 96.1 solve of K x = R. GMRES runs on the closure in the scaled variables of solve_balanced (ADJUST 1).
    Returns (x, info)."""
    S = Split(parts)
    nz, no = parts["nz"], parts["no"]
    dr, dc = scaling(K)
    drg, dcg = dr[:nz + no], dc[:nz + no]                 # the closure rows (c, p) and the unknowns (c, p) come first
    Rs_n = float(np.linalg.norm(dr * R))
    zero = np.zeros(nz + no)
    b = -drg * S.sweep(zero[:nz], zero[nz:], u0)[0]
    zu = np.zeros_like(u0)
    mv = {"n": 0, "check": 0}

    def matvec(y):
        mv["n"] += 1
        g = dcg * y
        return drg * S.sweep(g[:nz], g[nz:], zu)[0]

    def prec(r):
        S.n_prec += 1
        return np.concatenate([r[:nz], S.P.solve(r[nz:] / drg[nz:]) / dcg[nz:]])

    def resid(y):
        mv["check"] += 1
        x = S.full_x(dcg * y, u0)
        return float(np.linalg.norm(dr * (R - K @ x))) / Rs_n

    small0 = S.n_small
    t0 = time.perf_counter()
    # no restart: past the Krylov space's dimension (the closure's unknowns) the products add nothing and the
    # least-squares solution degrades in floating point (seen: 1000 products at rtol 1e-13 on n = 607, diverged)
    y, n_it, reached, _best = gmres(matvec, prec, b, resid, rtol, min(maxit, nz + no))
    it_s = time.perf_counter() - t0
    x = S.full_x(dcg * y, u0)
    res = float(np.linalg.norm(dr * (R - K @ x))) / Rs_n
    return x, {"n_it": n_it, "reached": bool(reached), "scaled_res": res, "q": parts["q"], "n_b": parts["nb"],
               "small_factor": S.small_factor, "small_in_products": 2 * parts["q"] * n_it,
               "small_total": S.n_small - small0, "small_s": S.small_s,
               "small_s_each": S.small_s / max(S.n_small, 1), "prec_solves": S.n_prec,
               "check_sweeps": mv["check"], "build_s": S.build_s, "iter_s": it_s}


def floor_res(K, R, parts, u0, xd):
    """r_floor (E #631 7690934693): the split side's residual function applied to the direct solution -- the band
    blocks rebuilt by the sweep from the direct solve's (c, p), the scaled full residual."""
    S = Split(parts)
    dr, _ = scaling(K)
    x = S.full_x(xd[:parts["nz"] + parts["no"]], u0)
    return float(np.linalg.norm(dr * (R - K @ x)) / np.linalg.norm(dr * R))


# ---------------------------------------------------------------- the cases
def case_step(n, C):
    """(B, k, ths): the step of the largest q for this C (E: N = 32 q = 14, 21, 31, 47)."""
    B = BC.Band(n, RATIO, BC.A23, C)
    qs = [len(A.step_points_a1(B, k)) - 1 for k in range(B.nc)]
    k = int(np.argmax(qs))
    return B, k, A.step_points_a1(B, k)


def _status(key):
    for line in open("/proc/self/status"):
        if line.startswith(key):
            return int(line.split()[1]) / 1024.0
    return float("nan")


def reset_peak():
    """Reset this process's peak RSS (VmHWM) to its current RSS (Linux: write 5 to /proc/self/clear_refs). The
    process peak (ru_maxrss) of a spawned worker already holds the imports' peak and hid half of a 500 MB array
    (T-i3's first run read 252 MB): the phases are read from VmHWM after a reset."""
    with open("/proc/self/clear_refs", "w") as fh:
        fh.write("5")


def rss_mb():
    """The peak RSS since the last reset_peak (MB)."""
    return _status("VmHWM")


def case_system(n, C):
    """The case's step system. The right side uses the initial perturbation as u0 (not the march's state at step k:
    marching to k would run the heavy direct steps before it and spoil this process's peak RSS; the system matrix K
    does not depend on u0)."""
    B, k, ths = case_step(n, C)
    u0 = BC.init_pert(B, IC)
    K, R, parts = assemble(B, k, u0, ths)
    return B, k, ths, u0, K, R, parts


def run_split(args):
    """The split solve of one case, in its own process (fresh RSS); stops at rtol."""
    n, C, rtol = args
    reset_peak()
    rss0 = rss_mb()
    B, k, ths, u0, K, R, parts = case_system(n, C)
    rss_k = rss_mb()
    x, info = solve_split(K, R, parts, u0, rtol=rtol)
    return {"N": n, "C": C, "k": k, "q": parts["q"], "n_b": parts["nb"], "rows": int(K.shape[0]), "rtol": rtol,
            "rss_start_mb": rss0, "rss_after_K_mb": rss_k, "rss_split_mb": rss_mb(), **info}, x


def run_direct(args):
    """The direct solve (solve_balanced) of the same case, in its own process, and r_floor."""
    n, C = args
    reset_peak()
    B, k, ths, u0, K, R, parts = case_system(n, C)
    rss_k = rss_mb()
    t0 = time.perf_counter()
    xd = A.solve_balanced(K, R)
    out = {"direct_s": time.perf_counter() - t0, "rss_direct_mb": rss_mb(), "rss_direct_after_K_mb": rss_k,
           "direct_res": A.solve_balanced.last_res}
    out["r_floor"] = floor_res(K, R, parts, u0, xd)
    return out, xd


def run_case(args):
    """One case: the direct solve first (r_floor; when asked), then the split solve stopping at
    max(1e-10, 2 r_floor) (E 7690934693; 1e-10 where there is no direct solve), each in a fresh process."""
    n, C, direct = args
    d, xd = in_process(run_direct, (n, C)) if direct else ({}, None)
    rtol = max(RTOL, 2.0 * d["r_floor"]) if direct else RTOL
    out, x = in_process(run_split, (n, C, rtol))
    out.update(d)
    if direct:
        out["rel_diff"] = float(np.linalg.norm(x - xd) / np.linalg.norm(xd))
    return out


def in_process(fn, args):
    """Run fn(args) in a fresh spawned process (one task per process: its own peak RSS)."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as ex:
        return ex.submit(fn, args).result()


# ---------------------------------------------------------------- the tool rows (E 7689460570 T-i1 .. T-i4, 7689466641 T-i5)
def _rss_probe(mb):
    reset_peak()
    a0 = rss_mb()
    x = np.ones(int(mb * 1024 * 1024 / 8))
    x[::4096] = 2.0
    return rss_mb() - a0


def tools():
    ok, info = {}, {}
    # T-i1 (E #631 7690934693, (b)): N = 16, the q = 14 step (C = 1/4): the split solve tightened to
    # max(1e-12, 2 r_floor) -- a means, not the line -- agrees with the direct solve to 1e-9 (relative; the pass line)
    B, k, ths, u0, K, R, parts = case_system(16, 0.25)
    xd = A.solve_balanced(K, R)
    rf = floor_res(K, R, parts, u0, xd)
    tight = max(1e-12, 2.0 * rf)
    x, inf = solve_split(K, R, parts, u0, rtol=tight)
    d1 = float(np.linalg.norm(x - xd) / np.linalg.norm(xd))
    ok["T-i1"], info["T-i1"] = d1 <= 1e-9, {"q": parts["q"], "r_floor": rf, "direct_res": A.solve_balanced.last_res,
                                            "rtol": tight, "rel_diff": d1, "n_it": inf["n_it"], "reached": inf["reached"],
                                            "scaled_res": inf["scaled_res"]}
    # T-i2: the product count's known answer: a near-identity diagonal system needs one product
    dg = 1.0 + 1e-14 * np.arange(10)
    xg, nit, reached, _r = gmres(lambda v: dg * v, lambda v: v, np.ones(10),
                                 lambda v: np.linalg.norm(dg * v - 1.0) / math.sqrt(10), 1e-10)
    ok["T-i2"], info["T-i2"] = nit == 1 and reached, {"n_it": nit}
    # T-i3: the RSS reading's known answer: 500 MB allocated reads 500 MB within 10 %
    got = in_process(_rss_probe, 500)
    ok["T-i3"], info["T-i3"] = abs(got - 500.0) <= 50.0, {"read_mb": got}
    # T-i4: the direct side solves the same system as band_a1.step_ploc_w (end value bit for bit)
    uq = xd[parts["pos"][parts["U_last"]][0]:parts["pos"][parts["U_last"]][1]]
    mine = B.project(parts["ms"][-1], uq)
    theirs = A.step_ploc_w(B, k, u0, ths)[0]
    ok["T-i4"], info["T-i4"] = bool(np.array_equal(mine, theirs)), {"max_abs_diff": float(np.abs(mine - theirs).max())}
    # T-i5: one sweep solves 2 q small band systems
    S = Split(parts)
    n0 = S.n_small
    S.sweep(np.zeros(parts["nz"]), np.zeros(parts["no"]), u0)
    ok["T-i5"], info["T-i5"] = S.n_small - n0 == 2 * parts["q"], {"q": parts["q"], "small": S.n_small - n0}
    return ok, info


# ---------------------------------------------------------------- the words (E's lines, fixed before)
def words(rows, direct_rss=None):
    """rows: the 8 cases. direct_rss: {(N, q): MB} of the direct solves (E's measure for N = 32 q = 47: 9419)."""
    allok = all(r["reached"] and r.get("rel_diff", 0.0) <= XLINE for r in rows)
    bad = [(r["N"], r["q"]) for r in rows if not (r["reached"] and r.get("rel_diff", 0.0) <= XLINE)]
    by = {(r["N"], r["C"]): r for r in rows}
    a = {C: by[(32, C)]["n_it"] / by[(16, C)]["n_it"] for C in CASES_C}
    b = {n: by[(n, CASES_C[-1])]["n_it"] / by[(n, CASES_C[0])]["n_it"] for n in CASES_N}
    if not allok:
        word = "収束しない"
    elif all(v <= 1.5 for v in a.values()) and all(v <= 1.5 for v in b.values()):
        word = "増えない"
    else:
        word = "増える"
    mem = None
    if direct_rss:
        mem = all(by[(32, C)]["rss_split_mb"] <= direct_rss[(32, by[(32, C)]["q"])] / 10.0
                  for C in CASES_C if (32, by[(32, C)]["q"]) in direct_rss)
    return {"word": word, "not_converged": bad, "N32_over_N16": a, "q_last_over_q_first": b,
            "memory_tenfold": mem}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--tools"]:
        ok, info = tools()
        print("TOOLS " + " ".join("%s=%s" % kv for kv in ok.items()), flush=True)
        print("TOOLS-INFO " + json.dumps(info), flush=True)
        return 0 if all(ok.values()) else 1
    out = argv[0]
    direct47 = "--direct47" in argv
    if os.path.exists(out):
        print("stage=stopped (output exists)", flush=True)
        return 2
    t0 = time.time()
    ok, info = tools()
    print("TOOLS " + " ".join("%s=%s" % kv for kv in ok.items()), flush=True)
    if not all(ok.values()):
        print("stage=stopped (tool rows)", flush=True)
        return 1
    rows = []
    for n in CASES_N:
        for C in CASES_C:
            direct = not (n == 32 and C == CASES_C[-1]) or direct47
            r = run_case((n, C, direct))
            rows.append(r)
            print("case N=%d C=%g q=%d n_it=%d reached=%s rel_diff=%s rss=%.0f MB %.0fs" % (
                n, C, r["q"], r["n_it"], r["reached"], r.get("rel_diff"), r["rss_split_mb"], time.time() - t0), flush=True)
    drss = {(r["N"], r["q"]): r["rss_direct_mb"] for r in rows if "rss_direct_mb" in r}
    if not direct47:
        drss[(32, rows[-1]["q"])] = 9419.0          # E's measure (7689460570): the direct solve of N = 32, q = 47
    w = words(rows, drss)
    rec = {"spec": "#631 B 7689420953 4 2 / 7689448822, E 7689460570 (2) / 7689466641; #518 sec. 96.1",
           "note": "試作の案 A1 の Ploc の 1 段の連立（CCD ではなく、CCD から導いた作用素でもない）を、96.1 節の作り（掃き＋前処理つきの GMRES）で解いた診断。band_a1.py は変えない。採用の判断ではない",
           "tools": ok, "tools_info": info, "cases": rows, "direct_rss_mb": {"%d_%d" % k: v for k, v in drss.items()},
           "words": w, "seconds": time.time() - t0}
    with open(out, "w") as fh:
        json.dump(rec, fh, ensure_ascii=False, indent=1, default=float)
    print("WORDS " + json.dumps(w, ensure_ascii=False, default=float), flush=True)
    print("stage=done %.0fs" % (time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
