"""#180 G2b / #472 (the user's caution 25, B / F 12-02 09:24): T3 was unreadable (all regions UNSETTLED). The pre-agreed
upper limit: change it ONCE to a readable configuration; if still unreadable -> F (B). Fixed and pushed before the run.
A diagnosis-sized record row (10 runs): the same configuration and reading as v5b_t3 (Y5 shape, density ratio 1e3,
viscosity ratio 55, moving, N = 32, 64; note 164's T3 words), with ONE change: the dt sequence one step finer,
dt = (0.125/64) / 2^k (k = 0..3, i.e. T3's k = 1..4), to bring the time differences toward the asymptotic range
(UNSETTLED's cause was not examined; this is the single retry). Form P1b only (the question is P1b's type in 2-D;
K-A's T3 is recorded) -> 8 runs + floors k = 3 with tol 1e-11 at N = 32, 64 (2).
Words: as v5b_t3.read (the heavy interior (0)/(a) -> "この配置（密度比 1e3・粘度比 55）で、重い相の内部は Δt 型が無い";
  otherwise "書かない"; the light interior and the band recorded; NOISE separate; < 10 faces -> 小さい).
  Added (the retry's purpose): if all three regions are still "定まらない" -> "直した配置でも読めない（F へ）".
Prediction (A's, weak): readable in at least one region; the light interior (b) as in 1-D (#180).
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

from prototypes.mac_v3 import v5b_run as R

DT0 = 0.125 / 64


def runs():
    return [("T3b", "P1b", "-", n, k, 1e-10) for n in (32, 64) for k in range(4)] + \
        [("T3b", "P1b", "-", n, 3, 1e-11) for n in (32, 64)]


def _do(a):
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.p1b import default_form
    from prototypes.mac_v3.stage1 import y5_run
    import time
    outdir, r = a
    p = os.path.join(outdir, R._name(r))
    if os.path.exists(p + ".npz"):
        return p
    _, form, _, n, k, tol = r
    t0 = time.time()
    with default_ka(), default_form("P1b"):
        rec = y5_run(n=n, translate=True, dtn=DT0 / 2 ** k * n, tol=tol, keep_fields=True)
    f, u, v = rec["fields"] if "fields" in rec else (np.zeros((n, n)),) * 3
    np.savez(p + ".tmp.npz", f=f, u=u, v=v, status=rec["status"], seconds=time.time() - t0)
    os.replace(p + ".tmp.npz", p + ".npz")
    print("run=%s %s %.0fs" % (R._name(r), rec["status"], time.time() - t0), flush=True)
    return p


def read(outdir):
    dc = R._dc()
    L = {}
    for r in runs():
        p = os.path.join(outdir, R._name(r) + ".npz")
        if os.path.exists(p):
            z = np.load(p)
            L[r] = {"f": z["f"], "q": np.concatenate([z["u"].ravel(), z["v"].ravel()]), "status": str(z["status"])}
    res = {"missing": [R._name(r) for r in runs() if r not in L], "record_row": True, "dt0": DT0}
    S = {n: [L.get(("T3b", "P1b", "-", n, k, 1e-10)) for k in range(4)] for n in (32, 64)}
    F = {n: L.get(("T3b", "P1b", "-", n, 3, 1e-11)) for n in (32, 64)}
    if any(x is None for n in S for x in S[n] + [F[n]]):
        res["word"] = "確かめられない（本が欠けている）"
        return res
    bad = [x["status"] for n in S for x in S[n] + [F[n]] if x["status"] != "DONE"]
    if bad:
        res["word"] = "確かめられない（本が %s）" % bad[0]
        return res
    Rg = {n: R._regions(n, S[n][3]["f"]) for n in (32, 64)}
    regs = {}
    for reg in ("重い相の内部", "軽い相の内部", "帯"):
        cnt = int(Rg[32][reg].sum())
        if cnt < 10:
            regs[reg] = {"rw": "領域が小さい", "faces_coarse": cnt}
            continue
        cf = [[x["q"][Rg[n][reg]] for x in S[n]] for n in (32, 64)]
        fl = [dc.noise_floor(cf[i][3], F[n]["q"][Rg[n][reg]]) for i, n in enumerate((32, 64))]
        c = dc.classify(cf[0], cf[1], DT0, floors=fl, kind="max")
        regs[reg] = {"classify": c["word"], "s": c.get("s"), "a": c["info"][1].get("a"), "faces_coarse": cnt,
                     "rw": R._regword(c)}
    res["regions"] = regs
    rws = [v["rw"] for v in regs.values()]
    h = regs["重い相の内部"]["rw"]
    if all(w == "定まらない" for w in rws):
        res["word"] = "直した配置でも読めない（F へ）"
    elif h == "領域が小さい":
        res["word"] = "確かめられない（領域が小さい）"
    else:
        res["word"] = "この配置（密度比 1e3・粘度比 55）で、重い相の内部は Δt 型が無い" if h == "無い" else "書かない"
    return res


def main(argv):
    from concurrent.futures import ProcessPoolExecutor
    outdir, out = argv[0], argv[1]
    os.makedirs(outdir, exist_ok=True)
    jobs = sorted([(outdir, r) for r in runs()], key=lambda a: -(a[1][3] ** 2) * 2 ** a[1][4])
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "5"))) as ex:
        list(ex.map(_do, jobs))
    res = read(outdir)
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float)
    print("stage=done", json.dumps({"word": res.get("word")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
