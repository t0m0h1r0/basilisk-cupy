"""#145 B 7468406361 / F (c-2): form Ploc(q, w) on top of form P (D's #518 94.1 (c-2), head beb4879): the pressure of the
band cells only is solved per sub-interval (q = 8), the outer pressure once per step (w = 2 cells around the cells whose
volume fraction changes in the step). The prototype's quantities (band_c1.Band: Grid3, the VOF, D, G); the sub-interval
masses and fluxes from the VOF advanced by dt / q (a Band with C / q).
Sub-interval j (j = 0 .. q - 1), given the inflow value c and the outer pressure force fbar = D_out^T pbar:
  v_j = (1 - W_j) c + W_j u_j - X_j (fbar / q + rho_j),  rho_j in range(D_B^T),  D_B v_j = 0
  m_{j+1} u_{j+1} = m_j u_j + Fin_j c - F_j v_j - fbar / q - rho'_j,  D_B u_{j+1} = 0   (the m_{j+1} projection on D_B)
The step closes with c = Sup(sum_j F_j v_j) / Fin_tot (the flux-weighted upstream average) and D_out <v> = 0,
<v> = (1/q) sum_j v_j: an affine map of (c, pbar), solved by GMRES (A's way: D's script uses dense matrices). Then the
projection of u_q in the m_q inner product onto D u = 0 (the whole grid).
q = 1 with an empty band is form P (tool row).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from prototypes.mac_v3 import band_c1 as BC

QL, WL = 8, 2


class Sub:
    """The sub-interval quantities of a coarse band B (q sub-intervals per step) and the band rows of each step."""

    def __init__(self, B, q=QL, w=WL):
        self.B, self.q, self.w = B, q, w
        self.Bq = BC.Band(B.n, B.ratio, B.a, B.C / q) if q > 1 else B
        self._fac = {}

    def band_cells(self, k):
        """The cells (x columns, all rows) whose volume fraction changes in step k, +- w in x."""
        n = self.B.n
        ch = np.abs(self.B.f[k + 1][:, 0] - self.B.f[k][:, 0]) > 1e-12
        mk = np.zeros(n, bool)
        if self.w >= 0:
            for e in np.nonzero(ch)[0]:
                for j in range(-self.w, self.w + 1):
                    mk[(e + j) % n] = True
        return np.repeat(mk, n)                                  # cell index i * n + j (x major)

    def _solver(self, M, DB):
        """M x + DB^T mu = r, DB x = s (DB with full row rank)."""
        nb = DB.shape[0]
        if nb == 0:
            lu = spla.splu(sp.csc_matrix(M))
            return lambda r, s=None: lu.solve(r)
        K = sp.bmat([[M, DB.T], [DB, None]], format="csc")
        lu = spla.splu(K)
        m = M.shape[0]

        def solve(r, s=None):
            R = np.concatenate([r, np.zeros(nb) if s is None else s])
            return lu.solve(R)[:m]
        return solve


def step_ploc(S, k, u0):
    """Form Ploc over coarse step k: returns u_{k+1}. The step as ONE sparse linear system (A's way; D's script uses
    dense maps): unknowns c, pbar and, per sub-interval j, v_j, mu_j (the band pressure of v), u_{j+1}, nu_j (that of
    the projection):
      (a) X_j^-1 v_j + D_B^T mu_j - X_j^-1 ((1 - W_j) c) + D_out^T pbar / q = X_j^-1 W_j u_j
      (b) D_B v_j = 0
      (c) m_{j+1} u_{j+1} + D_B^T nu_j - m_j u_j - Fin_j c + F_j v_j + D_out^T pbar / q = 0
      (d) D_B u_{j+1} = 0
      (e) Fin_tot c - Sup sum_j F_j v_j = 0          (f) D_out sum_j v_j / q = 0
    (u_0 is given: its terms go to the right side.) Then the projection of u_q in the m_q inner product."""
    B, Bq, q = S.B, S.Bq, S.q
    rows = S.band_cells(k)
    D = B.D
    DB, Do = D[rows], D[~rows]
    Do = Do[:-1]                              # the gauge: a pressure constant over ALL cells (pbar and the band's mu_j, nu_j
    #                                           together) has no gradient; one outer row dropped fixes it. The dropped
    #                                           row's constraint follows from the others (the rows of D sum to 0 on the
    #                                           periodic grid and the band rows hold for every v_j).
    ms = [Bq.m[k * q + j] for j in range(q + 1)]
    Fs = [Bq.flux(k * q + j) for j in range(q)]
    Fins = [B.Sup @ F for F in Fs]
    Fin_tot = sum(Fins)
    coefs = [BC.coef(ms[j], ms[j + 1], Fins[j], Fs[j]) for j in range(q)]
    nz, nb, no = u0.shape[0], DB.shape[0], Do.shape[0]
    # unknown blocks: 0 c, 1 pbar, then per j: v_j, mu_j, u_{j+1}, nu_j
    sizes = [nz, no] + [nz, nb, nz, nb] * q
    nblk = len(sizes)
    V = lambda j: 2 + 4 * j            # noqa: E731
    MU = lambda j: 3 + 4 * j           # noqa: E731
    U = lambda j: 4 + 4 * j            # noqa: E731  (u_{j+1})
    NU = lambda j: 5 + 4 * j           # noqa: E731
    blocks = [[None] * nblk for _ in range(nblk)]
    rhs = [np.zeros((sz,) + u0.shape[1:]) for sz in sizes]
    col = lambda w: BC._c(w, u0)                                    # noqa: E731
    diag = sp.diags
    DoT_q = (Do.T / q).tocsr()
    # equation rows reuse the block index of the unknown they are "for"
    for j in range(q):
        W, X = coefs[j]
        blocks[V(j)][V(j)] = diag(1.0 / X)                       # (a)
        if nb:
            blocks[V(j)][MU(j)] = DB.T
        blocks[V(j)][0] = diag(-(1.0 - W) / X)
        blocks[V(j)][1] = DoT_q
        if j == 0:
            rhs[V(j)] = col(W / X) * u0
        else:
            blocks[V(j)][U(j - 1)] = diag(-W / X)
        if nb:
            blocks[MU(j)][V(j)] = DB                              # (b)
        blocks[U(j)][U(j)] = diag(ms[j + 1])                      # (c)
        if nb:
            blocks[U(j)][NU(j)] = DB.T
        if j == 0:
            rhs[U(j)] = col(ms[0]) * u0
        else:
            blocks[U(j)][U(j - 1)] = diag(-ms[j])
        blocks[U(j)][0] = diag(-Fins[j])
        blocks[U(j)][V(j)] = diag(Fs[j])
        blocks[U(j)][1] = DoT_q
        if nb:
            blocks[NU(j)][U(j)] = DB                              # (d)
    blocks[0][0] = diag(Fin_tot)                                  # (e)
    for j in range(q):
        blocks[0][V(j)] = -(B.Sup @ diag(Fs[j]))
        blocks[1][V(j)] = (Do / q).tocsr()                        # (f)
    for a in range(nblk):                                         # empty blocks (nb = 0) keep their shape
        if sizes[a] == 0:
            for b in range(nblk):
                blocks[a][b] = None
                blocks[b][a] = None
    keep = [a for a in range(nblk) if sizes[a] > 0]
    Kb = [[blocks[a][b] if blocks[a][b] is not None else (sp.csr_matrix((sizes[a], sizes[b])) if a == b else None)
           for b in keep] for a in keep]
    K = sp.bmat(Kb, format="csc")
    R = np.concatenate([rhs[a] for a in keep])
    x = spla.splu(K).solve(R)
    off = np.cumsum([0] + [sizes[a] for a in keep])
    pos = {a: (off[i], off[i + 1]) for i, a in enumerate(keep)}
    uq = x[pos[U(q - 1)][0]:pos[U(q - 1)][1]]
    S.last_solve = {"res": float(np.linalg.norm(K @ x - R) / max(np.linalg.norm(R), 1e-300)), "size": int(K.shape[0]),
                    "band_cells": int(nb)}
    return B.project(ms[q], uq)


def march_ploc(ratio, C, a, ic, q=QL, w=WL, n=BC.N):
    B = BC.Band(n, ratio, a, C)
    S = Sub(B, q, w)
    u = BC.init_pert(B, ic)
    n0 = float(np.linalg.norm(np.sqrt(B.m[0]) * u))
    worst = 0.0
    for k in range(B.nc):
        u = step_ploc(S, k, u)
        worst = max(worst, S.last_solve["res"])
    return np.sqrt(B.m[-1]) * u / n0, worst


# ---------------------------------------------------------------- the (c-2) run (B #145 7468406361, F)
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

D_HEAD = "beb4879"
D_CELLS_PLOC = {
    (10.0, "L", 0.0): (3.98, 3.99), (10.0, "S", 0.0): (3.97, 3.99), (10.0, "L", BC.A23): (3.93, 3.84),
    (10.0, "S", BC.A23): (3.95, 3.99), (100.0, "L", 0.0): (3.66, 3.56), (100.0, "S", 0.0): (3.97, 3.99),
    (100.0, "L", BC.A23): (3.94, 3.46), (100.0, "S", BC.A23): (3.94, 3.98), (1e3, "L", 0.0): (3.96, 3.71),
    (1e3, "S", 0.0): (3.98, 3.99), (1e3, "L", BC.A23): (2.99, 2.99), (1e3, "S", BC.A23): (3.95, 3.95)}
D_COUNTS_PLOC = (11, 0, 1)
K1_D = (1.581e-03, 3.975e-04, 9.952e-05)                   # D 94.3: Ploc, 1e3, S, a = 0
HARD_RATIOS = BC.HARD_RATIOS
PRE_FRACTION = 0.1                                          # F #589 7468389580: quantity / line <= 0.1 before the run
PRE_RATIO, PRE_C = 1e6, 0.25                                # the most severe density ratio and the coarsest step of the run
K2_D = (10.0, "L", 2.0 / 3.0, 3.93)                         # D 94.3: Ploc, ratio 10, L, a = 2/3, r1 (C = 1/4, 1/8, 1/16)
TOOL_LINES = {"K0": 1e-10, "K1": 1e-3, "K1_res": 1e-9, "K2": 0.01}   # K2: D gave 2 digits


def line(ratio, n=BC.N):
    """Every hard row's line (F #589 7468389580; D's 94.2 / V0 / V4 form): max(1e-9, 100 x ratio x 4n x eps)."""
    return max(1e-9, 100.0 * ratio * 4 * n * np.finfo(float).eps)


def ploc_map(S):
    return lambda B, k, u: step_ploc(S, k, u)


def hard(form, a, ratios=HARD_RATIOS, C=0.25):
    """Per ratio: norm - 1 (the one-step map, mass inner product, divergence-free), mass, momentum (u lines),
    the uniform field's image - 1; every quantity against line(ratio)."""
    out = {}
    for ratio in ratios:
        B = BC.Band(BC.N, ratio, a, C)
        stepf = BC.STEPS[form] if form in BC.STEPS else ploc_map(Sub(B))
        saved = BC.STEPS.get("_tmp")
        BC.STEPS["_tmp"] = stepf
        try:
            m2 = BC.N * BC.N
            one = np.concatenate([np.ones(m2), np.zeros(m2)])
            x = BC.init_pert(B, "S")
            g = mom = unif = 0.0
            for k in range(B.nc):
                g = max(g, BC.one_step_norm(B, k, "_tmp") - 1.0)
                x1 = stepf(B, k, x)
                mom = max(mom, abs(float((B.m[k + 1][:m2] * x1[:m2]).sum() - (B.m[k][:m2] * x[:m2]).sum())) /
                          float((B.m[k][:m2] * np.abs(x[:m2])).sum()))
                unif = max(unif, float(np.abs(stepf(B, k, one) - one).max()))
                x = x1
        finally:
            BC.STEPS.pop("_tmp")
            if saved is not None:
                BC.STEPS["_tmp"] = saved
        dm = abs(float(B.m[-1].sum() - B.m[0].sum())) / float(B.m[0].sum())
        out[ratio] = {"growth_minus_1": g, "mass": dm, "momentum": mom, "uniform": unif, "line": line(ratio)}
    return out


def hard_ok(rows, frac=1.0):
    return bool(all(v[q] <= frac * v["line"] for v in rows.values() for q in ("growth_minus_1", "mass", "momentum",
                                                                           "uniform")))


def seqd_ploc(ratio, a, ic, Cs=BC.CS):
    xs = [march_ploc(ratio, C, a, ic) for C in Cs]
    return [float(np.linalg.norm(xs[j][0] - xs[j + 1][0])) for j in range(len(Cs) - 1)], max(x[1] for x in xs)


def cells_ploc():
    out = {}
    for ratio in BC.RATIOS:
        for ic, a in BC.CELLS:
            d, res = seqd_ploc(ratio, a, ic)
            r1, r2 = d[0] / d[1], d[1] / d[2]
            out[(ratio, ic, a)] = {"d": d, "r": [r1, r2], "gm": math.sqrt(r1 * r2), "word": BC.word(r1, r2, a, d),
                                   "solve_res": res}
    return out


def asym_ploc():
    out = {}
    for ic in ("L", "S"):
        d, res = seqd_ploc(100.0, 0.0, ic, BC.ASYM_CS)
        out[ic] = {"d": d, "r": [d[j] / d[j + 1] for j in range(len(d) - 1)], "solve_res": res}
    return out


def cost_rows(q=QL):
    """Per cell of travel at each C: the whole-grid pressure solves (the step's system holds pbar: 1, the final
    projection: 1) = 2 / C; the band systems inside the step's system: 2 q / C (counted as in D's 93); iterations 0
    (A solves the step's system directly)."""
    return {str(C): {"global_pressure": 2 / C, "band_systems": 2 * q / C, "iterations": 0} for C in BC.CS}


def tools():
    ok, info = {}, {}
    B = BC.Band(BC.N, 100.0, 0.0, 0.25)
    S = Sub(B, 1, -1)
    u = BC.init_pert(B, "S")
    d = float(np.abs(step_ploc(S, 0, u) - BC.step_P(B, 0, u)).max())
    ok["K0"], info["K0"] = d <= TOOL_LINES["K0"], d       # q = 1, empty band = form P
    dd, res = seqd_ploc(1e3, 0.0, "S")
    rel = [x / y - 1 for x, y in zip(dd, K1_D)]
    ok["K1"] = bool(max(abs(r) for r in rel) <= TOOL_LINES["K1"] and res <= TOOL_LINES["K1_res"])
    info["K1"] = {"d": dd, "rel": rel, "res": res}
    # K2 (E #590 7469168258 (a)): a = 2/3's known answer, ratio 10, L: r1 from C = 1/4, 1/8, 1/16
    ratio, ic, a2, r1 = K2_D
    d2, _ = seqd_ploc(ratio, a2, ic, BC.CS[:3])
    ok["K2"], info["K2"] = bool(abs(d2[0] / d2[1] - r1) <= TOOL_LINES["K2"]), d2[0] / d2[1]
    pre = pre_rows()
    ok["PRE"] = all(hard_ok(v, PRE_FRACTION) for v in pre.values())
    info["PRE"] = pre
    return ok, info


def pre_rows():
    """PRE (F #589 7468389580): the base (form P) hard rows at the most severe ratio and the coarsest step of the run,
    both band positions; read against PRE_FRACTION x line before anything else."""
    return {"P_%s" % ("0" if a == 0 else "2/3"): hard("P", a, ratios=(PRE_RATIO,), C=PRE_C) for a in (0.0, BC.A23)}


PRED_SOURCE = "D：#518 94 節（head beb4879。C の確かめ #482 7467071277）、E の升目の語 #145 7467077018、B #145 7468406361、F #589 7468389580。A：その読み"
PRED = {
    "土台の堅い行": {"D": "B 7468406361：本の最初に土台（形 P）の堅い行を、流す前に固定した丸めの線で読み直し、外れたら升目を読まずに止める。"
                         "F 7468389580：「丸め」の行の線は D の丸めの線の形 max(1e-9, 100 × 密度比 × 4n × ε)",
                    "A": "形 P × a = 0・2/3 × 密度比 10〜1e6（C = 1/4）：ノルム − 1・総質量・運動量・一様な場の像 − 1 が全て line(密度比) 以下。"
                         "外れたら升目・漸近を読まない"},
    "堅い（Ploc）": {"D": "94.2：形 Ploc(8, 2) のノルムの最大 − 1（C = 1/4、密度比 10〜1e6）a = 0：+8.9e-16〜+1.3e-15、a = 2/3：+4.4e-16〜+1.6e-15。"
                         "一様な場・運動量：1.3e-13・2.5e-15（a = 2/3）",
                    "A": "形 Ploc(8, 2) × a = 0・2/3 × 密度比 10〜1e6：4 つの量が line(密度比) 以下"},
    "升目（Ploc）": {"D": "94.3：形 Ploc(8, 2) の 12 升目、当たり・読めない・外れ 11・0・1（外れ：密度比 1e3・L・a = 2/3、2.99・2.99）。"
                         "全体の語：成立しない",
                    "A": "升目ごとに本の語を出し、模型の語（D_CELLS_PLOC に word を当てた物）と並べる。全体の語は外れ 0・読めない 0 の時だけ成立"},
    "漸近（Ploc）": {"D": "94.2：密度比 100・a = 0、C = 1/256 まで：縁の近く 3.66・3.56・3.64・3.77・3.88、滑らか 3.97・3.99・4.00・4.00・4.00",
                    "A": "記録（合否に入れない）"},
    "費用": {"D": "94.2：全体の圧力の解き 2/C 回、帯の小さい系 2q/C 回。反復の回数は模型に無い",
             "A": "記録（A は 1 ステップの式を 1 つの疎な連立の式として直接解く：反復 0）"},
}


def words(hp, hl, cells, asym):
    model = {k: BC.word(r1, r2, k[2]) for k, (r1, r2) in D_CELLS_PLOC.items()}
    ws = [v["word"] for v in cells.values()]
    hit = sum(w == "当たり" for w in ws)
    unread = sum(w.startswith("読めない") for w in ws)
    cnt = (hit, unread, len(ws) - hit - unread)
    return {"summary": {"土台の堅い行": "当たり" if all(hard_ok(v) for v in hp.values()) else "外れ",
                        "堅い_Ploc": "当たり" if all(hard_ok(v) for v in hl.values()) else "外れ",
                        "升目_Ploc": "%d・%d・%d" % cnt, "全体_Ploc": "成立" if cnt[1] == 0 and cnt[2] == 0 else "成立しない"},
            "model_words": {"%g_%s_%s" % (k[0], k[1], "0" if k[2] == 0 else "2/3"): w for k, w in model.items()},
            "same_as_model": sum(cells[k]["word"] == model[k] for k in cells)}


def main(argv=None):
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
           "note": "CCD ではない（試作の MAC・VOF・提供側の輸送）。形 Ploc(8, 2) は形 P の上。1 ステップの式を 1 つの疎な連立の式として直接解いた"}
    if not all(ok.values()):
        rec["words"] = {"all": "読まない（道具の行）"}
        json.dump(rec, open(out, "w"), ensure_ascii=False, default=float, indent=1)
        print("stage=stopped (tools)", flush=True)
        return 1
    hp = {"P_%s" % ("0" if a == 0 else "2/3"): hard("P", a) for a in (0.0, BC.A23)}
    print("stage=base-hard %.0fs" % (time.time() - t0), flush=True)
    rec["hard_base"] = hp
    if not all(hard_ok(v) for v in hp.values()):
        rec["words"] = {"all": "読まない（土台の堅い行が外れ：升目を読まない）"}
        json.dump(rec, open(out, "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
        print("stage=stopped (base hard rows)", flush=True)
        return 1
    hl = {"Ploc_%s" % ("0" if a == 0 else "2/3"): hard("Ploc", a) for a in (0.0, BC.A23)}
    print("stage=ploc-hard %.0fs" % (time.time() - t0), flush=True)
    cells = cells_ploc()
    print("stage=cells %.0fs" % (time.time() - t0), flush=True)
    asym = asym_ploc()
    print("stage=asym %.0fs" % (time.time() - t0), flush=True)
    w = words(hp, hl, cells, asym)
    rec.update(w, hard_ploc=hl, asym=asym, cost=cost_rows(), seconds=time.time() - t0,
               cells={"%g_%s_%s" % (k[0], k[1], "0" if k[2] == 0 else "2/3"): v for k, v in cells.items()})
    json.dump(rec, open(out, "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
    print("WORDS " + " ".join("%s=%s" % kv for kv in w["summary"].items()), flush=True)
    print("stage=done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
