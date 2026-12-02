"""#180 P1c stage B (fixed with v5c_run.py in the same commit; run ONLY after stage A's word "K-A・P1b より崩れない").
Runs: T1 P1c paths (i), (ii) N = 64, 128 k = 0..3 + floors (k = 3, tol 1e-13); T1 P1cA path (i) (the reserve (A), 8 +
floors 2); T2 P1c (Y5 moving, density ratio 1e3, uniform_mu, N = 32, 64, dt = (0.125/32)/2^k + floors tol 1e-11);
T3 P1c (Y5 as it is, viscosity ratio 55; record row). Words: v5b_run's (T1, T2) and v5b_t3's (T3) for one form; the
K-A / P1b values for side-by-side from docs/figures/v5b_p1b.json, v5b_t3.json.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

from prototypes.mac_v3 import v5b_run as R

T = 0.25


def runs():
    out = [("T1", f, p, n, k, 1e-12) for f, paths in (("P1c", ("i", "ii")), ("P1cA", ("i",))) for p in paths
           for n in (64, 128) for k in range(4)]
    out += [("T1", f, p, n, 3, 1e-13) for f, paths in (("P1c", ("i", "ii")), ("P1cA", ("i",))) for p in paths for n in (64, 128)]
    for row in ("T2", "T3"):
        out += [(row, "P1c", "-", n, k, 1e-10) for n in (32, 64) for k in range(4)]
        out += [(row, "P1c", "-", n, 3, 1e-11) for n in (32, 64)]
    return out


def _do(a):
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.p1b import default_form
    import time
    outdir, r = a
    p = os.path.join(outdir, R._name(r))
    if os.path.exists(p + ".npz"):
        return p
    row, form, path, n, k, tol = r
    t0 = time.time()
    with default_ka(), default_form(form):
        if row == "T1":
            from prototypes.mac_v3.y0 import y011_run
            u, v = y011_run(T / 64 / 2 ** k, n=n, nu=0.01 if path == "i" else 0.0, T=T, path=path, tol=tol)
            f, status = np.ones((n, n)), "DONE"
        else:
            from prototypes.mac_v3.stage1 import y5_run
            rec = y5_run(n=n, translate=True, dtn=0.125 / 32 / 2 ** k * n, tol=tol, uniform_mu=(row == "T2"),
                         keep_fields=True)
            status = rec["status"]
            f, u, v = rec["fields"] if "fields" in rec else (np.zeros((n, n)),) * 3
    np.savez(p + ".tmp.npz", f=f, u=u, v=v, status=status, seconds=time.time() - t0)
    os.replace(p + ".tmp.npz", p + ".npz")
    print("run=%s %s %.0fs" % (R._name(r), status, time.time() - t0), flush=True)
    return p


def read(outdir):
    dc = R._dc()
    L = {}
    for r in runs():
        p = os.path.join(outdir, R._name(r) + ".npz")
        if os.path.exists(p):
            z = np.load(p)
            L[r] = {"f": z["f"], "q": np.concatenate([z["u"].ravel(), z["v"].ravel()]), "status": str(z["status"])}
    res = {"missing": [R._name(r) for r in runs() if r not in L]}
    for f, paths in (("P1c", ("i", "ii")), ("P1cA", ("i",))):
        for path in paths:
            S = {n: [L.get(("T1", f, path, n, k, 1e-12)) for k in range(4)] for n in (64, 128)}
            Fl = {n: L.get(("T1", f, path, n, 3, 1e-13)) for n in (64, 128)}
            if any(x is None for n in S for x in S[n] + [Fl[n]]):
                res["T1_%s_%s" % (f, path)] = {"word": "確かめられない（本が欠けている）"}
                continue
            fl = [dc.noise_floor(S[n][3]["q"], Fl[n]["q"]) for n in (64, 128)]
            c = dc.classify([x["q"] for x in S[64]], [x["q"] for x in S[128]], T / 64, floors=fl, kind="max")
            rw = R._regword(c)
            res["T1_%s_%s" % (f, path)] = {"classify": c["word"], "s": c.get("s"), "a": c["info"][1].get("a"), "word":
                                           {"無い": "Δt 型が無い（単相）", "残る": "Δt 型が残る",
                                            "床より小さい": "時間の誤差が床より小さい（型は言わない）"}.get(rw, c["word"])}
    for row in ("T2", "T3"):
        S = {n: [L.get((row, "P1c", "-", n, k, 1e-10)) for k in range(4)] for n in (32, 64)}
        Fl = {n: L.get((row, "P1c", "-", n, 3, 1e-11)) for n in (32, 64)}
        if any(x is None for n in S for x in S[n] + [Fl[n]]):
            res[row] = {"word": "確かめられない（本が欠けている）"}
            continue
        bad = [x["status"] for n in S for x in S[n] + [Fl[n]] if x["status"] != "DONE"]
        if bad:
            res[row] = {"word": "確かめられない（本が %s）" % bad[0]}
            continue
        Rg = {n: R._regions(n, S[n][3]["f"]) for n in (32, 64)}
        regs = {}
        for reg in ("重い相の内部", "軽い相の内部", "帯"):
            cnt = int(Rg[32][reg].sum())
            if cnt < 10:
                regs[reg] = {"rw": "領域が小さい", "faces_coarse": cnt}
                continue
            cf = [[x["q"][Rg[n][reg]] for x in S[n]] for n in (32, 64)]
            fl = [dc.noise_floor(cf[i][3], Fl[n]["q"][Rg[n][reg]]) for i, n in enumerate((32, 64))]
            c = dc.classify(cf[0], cf[1], 0.125 / 32, floors=fl, kind="max")
            regs[reg] = {"classify": c["word"], "s": c.get("s"), "a": c["info"][1].get("a"), "faces_coarse": cnt,
                         "rw": R._regword(c)}
        rws = {k: v["rw"] for k, v in regs.items()}
        if row == "T3":
            h = rws["重い相の内部"]
            word = ("確かめられない（領域が小さい）" if h == "領域が小さい" else
                    "この配置（密度比 1e3・粘度比 55）で、重い相の内部は Δt 型が無い" if h == "無い" else "書かない")
        elif any(v == "領域が小さい" for v in rws.values()):
            word = "確かめられない（領域が小さい）"
        elif all(v == "無い" for v in rws.values()):
            word = "粘度一様の二相で、Δt 型が無い"
        elif any(v == "残る" for v in rws.values()):
            word = "Δt 型が残る（%s）" % "・".join(k for k, v in rws.items() if v == "残る")
        elif any(v == "定まらない" for v in rws.values()):
            word = "確かめられない（領域）"
        else:
            word = "判定できた領域は (0)・(a)、残りは時間の誤差が床より小さい（%s）" % "・".join(
                k for k, v in rws.items() if v == "床より小さい")
        res[row] = {"regions": regs, "word": word}
    return res


def main(argv):
    from concurrent.futures import ProcessPoolExecutor
    outdir, out = argv[0], argv[1]
    os.makedirs(outdir, exist_ok=True)
    jobs = sorted([(outdir, r) for r in runs()], key=lambda a: -(a[1][3] ** 2) * 2 ** a[1][4])
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "8"))) as ex:
        list(ex.map(_do, jobs))
    res = read(outdir)
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float)
    print("stage=done", json.dumps({k: v.get("word") for k, v in res.items() if isinstance(v, dict)}, ensure_ascii=False),
          flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
