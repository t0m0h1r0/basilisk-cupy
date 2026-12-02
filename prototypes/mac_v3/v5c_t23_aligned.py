"""#180 G2a (F 7346945187; C's finding on #496: y5_run's end time was not aligned -- ceil steps, the last step not
shortened): T2 and T3 of P1c's formal runs run AGAIN with the end time aligned to T, with the lines and words of the
spec #493 5.4 unchanged (only the time alignment changes). Fixed and pushed BEFORE the run; run after C / E OK (F).
The tool: stage1.y5_run(n_steps=m) -> dt = T / m exactly, the end at T (t_end_error recorded); m = m0 * 2^k with
m0 = ceil(T / (0.125/32)) per row (T = the row's period: T2 uniform viscosity, T3 viscosity ratio 55), so dt halves
exactly, dt0 = T / m0 (close to 0.125/32). The T/4, T/2 samples align only if m is a multiple of 4 (recorded).
Runs: T2 (Y5, moving, density ratio 1e3, uniform_mu) and T3 (Y5 as it is), P1c, N = 32, 64, k = 0..3 (tol 1e-10) +
floors k = 3 tol 1e-11: 20 runs.
Tool row: every run's |end time - T| <= 1e-12 -> "終わりの時刻がそろう"; otherwise the runs listed and nothing read.
Words: v5c_run_b.read's (T2: the V-5b T2 words; T3: the record row's), with dt0 = T / m0, read through
prototypes.time_alignment.classify_checked with the group built from each run's own time_record (the actual
steps, dt, t0, measure_steps of stage1.y5_run; C's important 1 on #496: never rebuilt from T / steps).
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

from prototypes.mac_v3 import v5b_run as R

DTREF = 0.125 / 32


def period(row):
    from cases.r0_shear import MU, RHO, Shear
    mu = (MU[0], MU[0]) if row == "T2" else MU
    return Shear(n=(1, 2), U=(1.0, 0.37), rho=RHO, mu=mu).period()


def runs():
    out = []
    for row in ("T2", "T3"):
        out += [(row, "P1c", "-", n, k, 1e-10) for n in (32, 64) for k in range(4)]
        out += [(row, "P1c", "-", n, 3, 1e-11) for n in (32, 64)]
    return out


def _do(a):
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.p1b import default_form
    from prototypes.mac_v3.stage1 import y5_run
    import time
    outdir, r = a
    p = os.path.join(outdir, R._name(r))
    if os.path.exists(p + ".npz"):
        return p
    row, form, _, n, k, tol = r
    m0 = int(math.ceil(period(row) / DTREF))
    t0 = time.time()
    with default_ka(), default_form(form):
        rec = y5_run(n=n, translate=True, tol=tol, uniform_mu=(row == "T2"), keep_fields=True, n_steps=m0 * 2 ** k)
    f, u, v = rec["fields"] if "fields" in rec else (np.zeros((n, n)),) * 3
    np.savez(p + ".tmp.npz", f=f, u=u, v=v, status=rec["status"], t_end_error=rec.get("t_end_error", np.inf),
             steps=m0 * 2 ** k, time_record=json.dumps(rec.get("time_record")))   # the run's actual time record
    os.replace(p + ".tmp.npz", p + ".npz")
    print("run=%s %s end_err %.1e %.0fs" % (R._name(r), rec["status"], rec.get("t_end_error", np.inf), time.time() - t0),
          flush=True)
    return p


def read(outdir):
    dc = R._dc()
    L = {}
    for r in runs():
        p = os.path.join(outdir, R._name(r) + ".npz")
        if os.path.exists(p):
            z = np.load(p)
            L[r] = {"f": z["f"], "q": np.concatenate([z["u"].ravel(), z["v"].ravel()]), "status": str(z["status"]),
                    "t_end_error": float(z["t_end_error"]), "steps": int(z["steps"]),
                    "time_record": json.loads(str(z["time_record"])) if "time_record" in z else None}
    res = {"missing": [R._name(r) for r in runs() if r not in L]}
    bad_t = {R._name(r): x["t_end_error"] for r, x in L.items() if not x["t_end_error"] <= 1e-12}
    res["tool"] = {"t_end_error_max": max((x["t_end_error"] for x in L.values()), default=None),
                   "word": "終わりの時刻がそろう" if not bad_t else "終わりの時刻がそろわない", "bad": bad_t,
                   "samples_aligned": {R._name(r): x["steps"] % 4 == 0 for r, x in L.items()}}
    if bad_t:
        return res
    for row in ("T2", "T3"):
        dt0 = period(row) / int(math.ceil(period(row) / DTREF))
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
            from prototypes.time_alignment import classify_checked, group_from_records   # E's method
            grp = {n: group_from_records(S[n]) for n in (32, 64)}       # the runs' ACTUAL steps / dt / t0 (C on #496)
            tr0 = S[32][0]["time_record"] or {}
            tg = {"t_end": period(row), "t_measure": tr0.get("t_measure_target", [])}
            c = classify_checked(cf[0], cf[1], S[32][0]["time_record"]["dt"] if S[32][0]["time_record"] else dt0,
                                 grp[32], grp[64], tg, floors=fl, kind="max")
            d = [[float(np.abs(cf[i][j] - cf[i][j + 1]).max()) for j in range(3)] for i in range(2)]
            regs[reg] = {"classify": c["word"], "s": c.get("s"), "a": (c["info"][1] or {}).get("a"), "faces_coarse": cnt,
                         "rw": ("INVALID" if c["word"].startswith("INVALID") else R._regword(c)), "differences": d,
                         "time_check": c["time_check"]["status"]}
        rws = {k: v["rw"] for k, v in regs.items()}
        if any(v == "INVALID" for v in rws.values()):
            res[row] = {"regions": regs, "word": "INVALID（終わりの時刻の不一致）", "dt0": dt0}
            continue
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
        res[row] = {"regions": regs, "word": word, "dt0": dt0}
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
