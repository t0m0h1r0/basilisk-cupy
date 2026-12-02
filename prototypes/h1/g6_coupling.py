"""#343 G6 (D's spec PR #479, design/343_g6_coupling_model_spec.md): the coupling model -- a compact interior (N4c cut at
the bands) and a low-order band (B1 the donor value, B2 KCp0). A's draft of the runs and the script (D's spec section 1:
"本の表・台本・記録の形は A の起草"); NOT run until #479's C / E OK (F). D's predictions and readings are copied from
the spec (section 3) when the runs are fixed.

The model: design/checks/343_h1_candidate2.py's (D's) 1-D periodic model (geom2: arithmetic dual masses, the swept
slabs' exact masses, cut), loaded from a checkout. Faces: face i = the upper face of the control volume i (the flux out of
i for the flow to the right, out[i] its mass).
Face classes (spec 1): band = cut[i] (the donor volume or the swept slab cut by the interface) or within k cells of the
interface at the step's start (|x_f - a|, |x_f - b| <= k h, x_f = (i + 1.5) h); interior otherwise.
Interior faces (N4c cut per run of consecutive interior faces): 1/4 f_{j-1} + f_j + 1/4 f_{j+1} = 3/4 (w_j + w_{j+1}) inside
  the run; the run's first face (2 w_j + 5 w_{j+1} - w_{j+2}) / 6, its last face (-w_{j-1} + 5 w_j + 2 w_{j+1}) / 6 (spec);
  a run of fewer than 3 faces -> band faces. The carried value w^ = f_R - (C/2)[Delta - (1 - 2C/3) w6] (180_models.swept)
  with f_L the donor's lower face: for the run's first face, f_L is NOT in the run: A's choice (a question to D) -- the
  three-point one-sided value from the run's volumes, f_L = (11 w_j - 7 w_{j+1} + 2 w_{j+2}) / 6 (exact to quadratics;
  the same quadratic as the face's f_R: D confirmed on #480; no band value enters).
Band faces: B1 w^ = w_i (donor); B2 KCp0's value (343_h1_candidate2.step2 with the limiter removed).
Controls: T1 density ratio 1, no band (the periodic N4c: 180_models.swept "N4c"); T2 density ratio 1, the band forced;
  T3 the UNCUT N4c (periodic faces) for the interior faces + the band B1 (4th model's variant (iv)).
Update: m1 w' = mm w - out w^ + roll(out w^, 1) (D's flux form).
"""

from __future__ import annotations

import importlib.util
import os

import numpy as np

M = None


def load(checks):
    global M
    if M is None:
        spec = importlib.util.spec_from_file_location("c2", os.path.join(checks, "343_h1_candidate2.py"))
        M = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(M)
    return M


def _kcp0(w, G, C):
    mm, out = G["mm"], G["out"]
    a_, b_ = np.roll(w, -1) - w, w - np.roll(w, 1)
    xg, xe = G["xst"], G["xs"]
    dD, dU = np.roll(xg, -1) - xg, xg - np.roll(xg, 1)
    dD, dU = np.where(dD <= 0, dD + 1.0, dD), np.where(dU <= 0, dU + 1.0, dU)
    gD, gU = np.minimum(1.0, np.roll(mm, -1) / mm), np.minimum(1.0, np.roll(mm, 1) / mm)
    w0 = (2.0 - C) / 3.0
    wa, wb = gD * (w0 + (1.0 - w0) * (1.0 - gU)), gU * ((1.0 - w0) + w0 * (1.0 - gD))
    return w + (xe - xg) * (wa * a_ / dD + wb * b_ / dU)


def band_mask(G, n, a, b, k, force=True):
    h = 1.0 / n
    xf = (np.arange(n) + 1.5) * h
    dist = np.minimum(np.abs(np.mod(xf - a + 0.5, 1.0) - 0.5), np.abs(np.mod(xf - b + 0.5, 1.0) - 0.5))
    return G["cut"] | (dist <= k * h + 1e-12) if force else np.zeros(n, bool)


def _runs(interior):
    """The maximal runs of consecutive interior faces (periodic): lists of face indices."""
    n = interior.size
    if interior.all():
        return [list(range(n))], True
    start = int(np.argmin(interior))                    # a band face
    out, cur = [], []
    for s in range(1, n + 1):
        i = (start + s) % n
        if interior[i]:
            cur.append(i)
        elif cur:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out, False


def carried(w, G, C, n, band, kind_band, cut_n4c=True):
    """w^ for every face."""
    wh = w.copy() if kind_band == "B1" else _kcp0(w, G, C)
    if not cut_n4c:                                       # T3: the periodic (uncut) N4c on the interior faces
        return np.where(band, wh, w + M.A2.HM.MO.swept(w, C, "N4c"))
    runs, periodic = _runs(~band)
    for run in runs:
        if periodic:
            full = w + M.A2.HM.MO.swept(w, C, "N4c")
            return full
        L = len(run)
        if L < 3:
            continue                                      # stays a band face
        idx = np.array(run)
        nxt = lambda j, o: w[(j + o) % n]                # noqa: E731
        f = np.zeros(L)
        A = np.zeros((L, L))
        r = np.zeros(L)
        for q, j in enumerate(idx):
            if q == 0:
                A[q, q], r[q] = 1.0, (2 * nxt(j, 0) + 5 * nxt(j, 1) - nxt(j, 2)) / 6.0
            elif q == L - 1:
                A[q, q], r[q] = 1.0, (-nxt(j, -1) + 5 * nxt(j, 0) + 2 * nxt(j, 1)) / 6.0
            else:
                A[q, q - 1], A[q, q], A[q, q + 1], r[q] = 0.25, 1.0, 0.25, 0.75 * (nxt(j, 0) + nxt(j, 1))
        f = np.linalg.solve(A, r)
        for q, j in enumerate(idx):
            fR = f[q]
            fL = f[q - 1] if q > 0 else (11 * nxt(j, 0) - 7 * nxt(j, 1) + 2 * nxt(j, 2)) / 6.0
            dl = fR - fL
            w6 = 6.0 * (w[j] - 0.5 * (fL + fR))
            wh[j] = fR - 0.5 * C * (dl - (1.0 - 2.0 * C / 3.0) * w6)
    return wh


def band_ivL(G, n, ratio):
    """NOT USED (kept as a record of A's mistaken change 901ff5e, reverted: D / F on #343 -- T3's k-cell band was as the
    spec; D's prediction had not looked at the band's width). The 4th model's variant (iv-L) face set
    (design/checks/180_models.step, lim "ivL"): the faces out of a control volume whose mass decreases (beta < 1 - 1e-12)
    or whose donor and its two neighbours are not all of one pure phase; the first run used k = 4 cells + cut instead."""
    h = 1.0 / n
    mm, out = G["mm"], G["out"]
    beta = np.maximum(mm - out, 0.0) / out
    small = beta < 1.0 - 1e-12
    if ratio == 1.0:
        return small
    ph, pl = np.abs(mm - h) <= 1e-12 * h, np.abs(mm - h / ratio) <= 1e-12 * h
    same = (ph & np.roll(ph, 1) & np.roll(ph, -1)) | (pl & np.roll(pl, 1) & np.roll(pl, -1))
    return small | ~same


def step(w, G, C, n, a, b, k, kind_band, force=True, cut_n4c=True, ratio=None):
    band = band_mask(G, n, a, b, k, force)      # T3 too: k cells + cut (as the spec; A's 901ff5e change to (iv-L) reverted)
    wh = carried(w, G, C, n, band, kind_band, cut_n4c)
    mm, out = G["mm"], G["out"]
    m1 = mm - out + np.roll(out, 1)
    return (mm * w - out * wh + np.roll(out * wh, 1)) / m1, m1


# --- the readings' quantities (spec section 2), each as D's candidate2 functions with this step ------------------------
CASES = {"T1": dict(ratio=1.0, force=False, band="B1", cut=True), "T2": dict(ratio=1.0, force=True, band="B1", cut=True),
         "T3": dict(ratio=None, force=True, band="B1", cut=False)}


def op_norm(ratio, off, kind_band, k, steps=256, force=True, cut=True):
    n, C = M.HM.N3_, M.HM.C3_
    h = 1.0 / n
    a, b = (8 + off) * h, (24 + off) * h
    P = np.eye(n)
    m0 = M.geom2("dual", n, ratio, C, a, b)["mm"]
    best, marks = 0.0, {}
    for s_ in range(1, steps + 1):
        G = M.geom2("dual", n, ratio, C, a, b)
        A = np.stack([step(col, G, C, n, a, b, k, kind_band, force, cut, ratio)[0] for col in np.eye(n)], axis=1)
        P = A @ P
        m1 = G["mm"] - G["out"] + np.roll(G["out"], 1)
        with np.errstate(over="ignore", invalid="ignore"):
            v = np.sqrt(m1)[:, None] * P / np.sqrt(m0)[None, :]
            best = max(best, float(np.linalg.norm(v, 2)) if np.isfinite(v).all() else np.inf)
        if s_ in (256, 1024, 4096):
            marks[s_] = best
        if not np.isfinite(best):
            break
        a, b = a + C * h, b + C * h
        if a >= 1.0:
            a, b = a - 1.0, b - 1.0
    return best, marks


def run_err(n, ratio, kind_band, k, C=0.4, travel=0.37, force=True, cut=True, func=None):
    """The smooth field sin 2 pi x carried by `travel` (spec 2 (b)); returns |w - exact| and the distance (in cells) of
    each control volume from the nearer band edge at the end (for the d-filtered maximum)."""
    h = 1.0 / n
    a0, b0 = 0.2, 0.6
    func = func or M.smooth
    w = M.A2.exact("dual", lambda x: func(x, a0), n, ratio, a0, b0)
    a, b = a0, b0
    steps = int(travel * n / C)
    for _ in range(steps):
        G = M.geom2("dual", n, ratio, C, a, b)
        w, _ = step(w, G, C, n, a, b, k, kind_band, force, cut, ratio)
        a, b = a + C * h, b + C * h
        if a >= 1.0:
            a, b = a - 1.0, b - 1.0
    tr = steps * C * h
    ex = M.A2.exact("dual", lambda x: func(x - tr, a0), n, ratio, a0 + tr, b0 + tr)
    xc = (np.arange(n) + 1.0) * h
    e_a, e_b = a0 + tr, b0 + tr
    dist = np.minimum(np.abs(np.mod(xc - e_a + 0.5, 1.0) - 0.5), np.abs(np.mod(xc - e_b + 0.5, 1.0) - 0.5)) / h
    return np.abs(w - ex), dist - k                          # cells beyond the band's edge (band = k cells)


# --- the runs and D's readings (spec section 3; copied, fixed with the runs) -------------------------------------------
KS = (2, 4, 8)
BANDS = ("B1", "B2")
RATIOS = (1.0, 1e3, 1e6)
NS = (64, 128, 256, 512, 1024)
DS = (0, 4, 8, 16, 32, 64)                           # 32, 64: a record at N = 1024 (spec 3, 補足 2)
SCAN = (10.0, 30.0, 100.0, 300.0, 3e3, 1e4, 1e5)   # (Ga) the density-ratio scan, k = 4 (spec 3, 補足 2)


def growth(kind_band, k, ratio, force=True, cut=True, steps=None):
    """The max-value growth (as candidate2.growth: N = 64, 30/C steps, a 1e-3 noise)."""
    n, C = M.HM.N3_, M.HM.C3_
    h = 1.0 / n
    a, b = 8 * h, 24 * h
    w = np.sin(2 * np.pi * (np.arange(n) + 1) * h) + 1e-3 * np.random.default_rng(0).standard_normal(n)
    w0 = float(np.abs(w).max())
    g = 1.0
    for _ in range(steps or int(30 / C)):
        G = M.geom2("dual", n, ratio, C, a, b)
        w, _ = step(w, G, C, n, a, b, k, kind_band, force, cut, ratio)
        g = max(g, float(np.abs(w).max()) / w0)
        a, b = a + C * h, b + C * h
        if a >= 1.0:
            a, b = a - 1.0, b - 1.0
    return g


def main(argv):
    import json
    from concurrent.futures import ProcessPoolExecutor  # noqa: F401
    checks, out = argv[0], argv[1]
    load(checks)
    R = {"norm": {}, "long": {}, "growth": {}, "err": {}}

    def dump(stage):                                      # C's minor on #480: the results written as they come
        json.dump(dict(R, stage=stage), open(out + ".partial", "w"), ensure_ascii=False,
                  default=lambda x: float(x) if np.isscalar(x) else str(x))
        print("stage=%s" % stage, flush=True)
    # (G0) the tools: T3 grows; T1's order p0
    # T3 per band width (spec PR #481, "道具の行 T3 の直し"): k = 2 (1, 1e3, 1e6) is (G0); k = 8 (1, 1e6) and
    # k = 4 (1, 1e6, 1e8) are recorded with their words, read even if they miss
    R["norm"]["T3"] = {"k2": {r: op_norm(r, 0.0, "B1", 2, cut=False)[0] for r in (1.0, 1e3, 1e6)},
                       "k8": {r: op_norm(r, 0.0, "B1", 8, cut=False)[0] for r in (1.0, 1e6)},
                       "k4": {r: op_norm(r, 0.0, "B1", 4, cut=False)[0] for r in (1.0, 1e6, 1e8)}}
    e = [run_err(n, 1.0, "B1", 0, force=False)[0].max() for n in (512, 1024)]
    p0 = float(np.log2(e[0] / e[1]))
    R["p0"] = p0
    dump("G0_tools")
    # (G0) the guard rows (spec 3, 補足 2): T2 against T1, and T2's long time
    R["norm"]["T1"] = op_norm(1.0, 0.0, "B1", 4, force=False)[0]
    for kb in BANDS:
        for k in KS:
            R["long"]["T2|%s|%d" % (kb, k)] = op_norm(1.0, 0.0, kb, k, steps=4096)[1]
    dump("G0_guard")
    # (Ga) the density-ratio scan (k = 4)
    for kb in BANDS:
        for r in SCAN:
            for off in (0.0, 0.3):
                R["norm"]["%s|4|%g|%g" % (kb, r, off)] = op_norm(r, off, kb, 4)[0]
    # (Ga)
    for kb in BANDS:
        for k in KS:
            for r in RATIOS:
                for off in (0.0, 0.3):
                    R["norm"]["%s|%d|%g|%g" % (kb, k, r, off)] = op_norm(r, off, kb, k)[0]
            R["norm"]["T2|%s|%d" % (kb, k)] = {off: op_norm(1.0, off, kb, k)[0] for off in (0.0, 0.3)}
            R["long"]["%s|%d" % (kb, k)] = op_norm(1e3, 0.0, kb, k, steps=4096)[1]
            R["growth"]["%s|%d" % (kb, k)] = {r: growth(kb, k, r) for r in RATIOS}
            R["growth"]["T2|%s|%d" % (kb, k)] = growth(kb, k, 1.0)
    dump("Ga")
    # (Gb), (Gc)
    for kb in BANDS:
        for k in KS:
            for r in (1e3, 1e6):
                rows = {}
                for n in NS:
                    err, dist = run_err(n, r, kb, k)
                    rows[n] = {"max": float(err.max()), "L1": float(err.mean()), "L2": float(np.sqrt((err ** 2).mean())),
                               **{"d%d" % d: float(err[dist >= d].max()) if (dist >= d).any() else None for d in DS}}
                R["err"]["%s|%d|%g" % (kb, k, r)] = rows
                dump("Gb_%s_%d_%g" % (kb, k, r))
    od = lambda a, b: float(np.log2(a / b)) if a and b else float("nan")   # noqa: E731
    W = {}
    g3 = R["norm"]["T3"]
    W["G0"] = bool(g3["k2"][1e6] > 2 * g3["k2"][1.0] and 2.7 <= p0 <= 3.3)
    W["T3_k8_within_1.05"] = bool(g3["k8"][1e6] <= 1.05 * g3["k8"][1.0])          # recorded (spec: read even if it misses)
    W["T3_k4_1e8_over_2"] = bool(g3["k4"][1e8] > 2 * g3["k4"][1.0])              # recorded
    guard = True
    for kb in BANDS:
        for k in KS:
            t2 = R["norm"]["T2|%s|%d" % (kb, k)]
            guard &= all(t2[off] <= 2 * R["norm"]["T1"] for off in (0.0, 0.3))
            L2 = R["long"]["T2|%s|%d" % (kb, k)]
            guard &= all(L2.get(s_, np.inf) <= 1.05 * L2.get(256, np.inf) for s_ in (1024, 4096))
    W["G0_guard"] = bool(guard)
    ga = True
    for kb in BANDS:
        for k in KS:
            t2 = R["norm"]["T2|%s|%d" % (kb, k)]
            for off in (0.0, 0.3):
                for r in (1e3, 1e6):
                    ga &= R["norm"]["%s|%d|%g|%g" % (kb, k, r, off)] <= 2 * t2[off]
                ga &= R["norm"]["%s|%d|%g|%g" % (kb, k, 1e6, off)] <= 1.05 * R["norm"]["%s|%d|%g|%g" % (kb, k, 1e3, off)]
            L = R["long"]["%s|%d" % (kb, k)]
            ga &= all(L.get(s_, np.inf) <= 1.05 * L[256] for s_ in (1024, 4096))
            if k == 4:
                for r in SCAN:
                    for off in (0.0, 0.3):
                        ga &= R["norm"]["%s|4|%g|%g" % (kb, r, off)] <= 2 * t2[off]
            gr = R["growth"]["%s|%d" % (kb, k)]
            ga &= all(gr[r] <= 1.05 * R["growth"]["T2|%s|%d" % (kb, k)] for r in (1e3, 1e6))
    W["Ga"] = bool(ga)
    gb1, gb2, gc = True, {}, True
    for kb in BANDS:
        for k in KS:
            for r in (1e3, 1e6):
                rows = R["err"]["%s|%d|%g" % (kb, k, r)]
                for d in (8, 16):
                    gb1 &= abs(od(rows[512]["d%d" % d], rows[1024]["d%d" % d]) - p0) <= 0.3
                gb2["%s|%d|%g" % (kb, k, r)] = od(rows[512]["max"], rows[1024]["max"])
    W["Gb1"] = bool(gb1)
    for kb in BANDS:
        for r in (1e3, 1e6):
            o = [od(R["err"]["%s|%d|%g" % (kb, k, r)][512]["d8"], R["err"]["%s|%d|%g" % (kb, k, r)][1024]["d8"]) for k in KS]
            gc &= max(o) - min(o) <= 0.3
            m = [R["err"]["%s|%d|%g" % (kb, k, r)][1024]["max"] for k in KS]
            gc &= max(m) <= 2 * min(m)
    W["Gc"] = bool(gc)
    R["Gb2_orders"] = gb2
    if not W["G0"]:
        word = ("切らない形の増加を再現できない：道具の誤り。ほかの行を読まない" if 2.7 <= p0 <= 3.3 else
                "道具の誤り（内部の形の作りが 4 本目と違う）：ほかの行を読まない")
    elif not W["G0_guard"]:
        word = "区間の端の閉じ方が増える（密度比に依らない）：閉じ方の選び直しが要る"
    elif W["Ga"]:
        word = "コンパクトな内部を相の区間に切り、帯を低次にした結合は、走査した全ての密度比で増えない（この模型）"
    else:
        word = "増える：この結合は、そのままでは不成立（どの形・どの k・どの密度比かは記録）"
    R["words"] = W
    R["word"] = word
    R["word_Gb1"] = "内部の次数は保たれる（帯から 8 セル以上）" if W["Gb1"] else "内部の次数は保たれない（記録の d・形）"
    json.dump(R, open(out, "w"), ensure_ascii=False, default=lambda x: float(x) if np.isscalar(x) else str(x))
    print("stage=done", json.dumps({"word": word, "Gb1": R["word_Gb1"], "W": W, "p0": p0}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
