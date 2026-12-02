"""#180 V-5b (G2; F 12-02 08:29 on #472): T3 added as a RECORD row with the same fixed lines (note 164, third draft):
Y5's configuration as it is (density ratio 1e3, viscosity ratio 55), moving, N = 32, 64, dt = (0.125/32) / 2^k (k = 0..3),
forms P1b and KA (16) + floors k = 3 with tol 1e-11 (4). Not counted for any pass / fail; listed apart from T1, T2.
Fixed and pushed before the run. The regions, the floor and the classify words as v5b_run.read.
Words (note 164's T3 row): the heavy interior (0) / (a) -> "この配置（密度比 1e3・粘度比 55）で、重い相の内部は Δt 型が無い";
  otherwise "書かない"; the light interior and the band: recorded only. A region with < 10 faces -> "確かめられない（領域が小さい）".
Prediction (D's 7.3 (iii)): the heavy interior (0) or (a) (weak-medium); the light interior and the band: none.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

from prototypes.mac_v3 import v5b_run as R


def runs():
    return [("T3", form, "-", n, k, 1e-10) for form in ("P1b", "KA") for n in (32, 64) for k in range(4)] + \
        [("T3", form, "-", n, 3, 1e-11) for form in ("P1b", "KA") for n in (32, 64)]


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
    with default_ka(), default_form("P1b" if form == "P1b" else "plain"):
        rec = y5_run(n=n, translate=True, dtn=0.125 / 32 / 2 ** k * n, tol=tol, keep_fields=True)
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
    res = {"missing": [R._name(r) for r in runs() if r not in L], "record_row": True}
    for form in ("P1b", "KA"):
        S = {n: [L.get(("T3", form, "-", n, k, 1e-10)) for k in range(4)] for n in (32, 64)}
        F = {n: L.get(("T3", form, "-", n, 3, 1e-11)) for n in (32, 64)}
        if any(x is None for n in S for x in S[n] + [F[n]]):
            res["T3_%s" % form] = {"word": "確かめられない（本が欠けている）"}
            continue
        bad = [x["status"] for n in S for x in S[n] + [F[n]] if x["status"] != "DONE"]
        if bad:
            res["T3_%s" % form] = {"word": "確かめられない（本が %s）" % bad[0]}
            continue
        Rg = {n: R._regions(n, S[n][3]["f"]) for n in (32, 64)}
        regs = {}
        for reg in ("重い相の内部", "軽い相の内部", "帯"):
            cnt = int(Rg[32][reg].sum())
            if cnt < 10:
                regs[reg] = {"rw": "領域が小さい", "faces_coarse": cnt}
                continue
            cf = [[x["q"][Rg[n][reg]] for x in S[n]] for n in (32, 64)]
            fl = [dc.noise_floor(cf[i][3], F[n]["q"][Rg[n][reg]]) for i, n in enumerate((32, 64))]
            c = dc.classify(cf[0], cf[1], 0.125 / 32, floors=fl, kind="max")
            regs[reg] = {"classify": c["word"], "s": c.get("s"), "a": c["info"][1].get("a"), "faces_coarse": cnt,
                         "rw": R._regword(c)}
        h = regs["重い相の内部"]["rw"]
        word = ("確かめられない（領域が小さい）" if h == "領域が小さい" else
                "この配置（密度比 1e3・粘度比 55）で、重い相の内部は Δt 型が無い" if h == "無い" else "書かない")
        res["T3_%s" % form] = {"regions": regs, "word": word}
    return res


def main(argv):
    from concurrent.futures import ProcessPoolExecutor
    outdir, out = argv[0], argv[1]
    os.makedirs(outdir, exist_ok=True)
    jobs = sorted([(outdir, r) for r in runs()], key=lambda a: -(a[1][3] ** 2) * 2 ** a[1][4])
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "6"))) as ex:
        list(ex.map(_do, jobs))
    res = read(outdir)
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float)
    print("stage=done", json.dumps({k: v.get("word") for k, v in res.items() if isinstance(v, dict) and "word" in v},
                                   ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
