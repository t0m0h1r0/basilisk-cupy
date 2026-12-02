"""#180 G2a (F 12-02, comment 7346096941): where does T2's dt first-order come from -- remove one thing at a time. A
DIAGNOSIS (9 runs, N = 32 only). The reading table is F's text, fixed here and pushed BEFORE the run.
Base: T2 of P1c's formal runs (Y5's shape, moving, density ratio 1e3, uniform viscosity, P1c with K-A; N = 32,
dt = (0.125/32) / 2^k; fields in the job directory v5c_runs_b, k = 0..3; prototypes/mac_v3/v5c_run_b.py at 8aca39d).
  D0  T2, P1c, N = 32, ONE more run at dt0 / 16 (k = 4): values only (no word) -- whether the finest pair's jump goes on.
  D1  T2's configuration with density ratio 1 (viscosity, grid, dt the same), k = 0..3: 4 runs.
  D2  T2's configuration with nu = 0 in the SOLVER (no form that freezes only the interface transport exists): the
      initial field and the period T are T2's (the uniform-viscosity exact solution; the exact solution with nu = 0
      cannot be built: cases.r0_shear.Shear divides by the viscosity), the solver's viscosity (0, 0)
      (stage1.y5_run(solver_mu=(0, 0))), k = 0..3: 4 runs. Chosen before the run (F: "どちらにしたかを流す前に書く").
Reading (F's text; A's reading of "最初の 2 つの差の比 … 両方": the TWO ratios r1 = d0/d1 and r2 = d1/d2 of the three
  consecutive differences d_k = max |q_k - q_{k+1}| of the four runs, per region): per D1, D2 and per region (heavy
  interior, light interior, band: v5b_run._regions on the finest run's final f) -- both in [1.8, 2.2] -> "Δt の 1 次が残る";
  both in [3.5, 4.5] -> "Δt の 1 次が消える"; otherwise "読めない". D0: values only. A removed thing with "消える" is a
  candidate source (not a cause word).
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

DT0 = 0.125 / 32


def job(a):
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.p1b import default_form
    from prototypes.mac_v3.stage1 import y5_run
    outdir, (name, k) = a
    p = os.path.join(outdir, "%s_k%d.npz" % (name, k))
    if os.path.exists(p):
        return p
    kw = dict(n=32, translate=True, dtn=DT0 / 2 ** k * 32, uniform_mu=True, keep_fields=True)
    if name == "D1":
        kw["ratio"] = 1.0
    if name == "D2":
        kw["solver_mu"] = (0.0, 0.0)
    with default_ka(), default_form("P1c"):
        rec = y5_run(**kw)
    f, u, v = rec["fields"] if "fields" in rec else (np.zeros((32, 32)),) * 3
    np.savez(p + ".tmp.npz", f=f, u=u, v=v, status=rec["status"])
    os.replace(p + ".tmp.npz", p)
    print("run=%s k%d %s %.0fs" % (name, k, rec["status"], rec["seconds"]), flush=True)
    return p


def _load(p):
    z = np.load(p)
    return z["f"], np.concatenate([z["u"].ravel(), z["v"].ravel()]), str(z["status"])


def main(argv):
    from concurrent.futures import ProcessPoolExecutor
    from prototypes.mac_v3.v5b_run import _regions
    base_dir, outdir, out = argv[0], argv[1], argv[2]
    os.makedirs(outdir, exist_ok=True)
    jobs = [(outdir, ("D0", 4))] + [(outdir, (nm, k)) for nm in ("D1", "D2") for k in range(4)]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "9"))) as ex:
        list(ex.map(job, sorted(jobs, key=lambda a: -a[1][1])))
    res = {"diagnosis": True}
    series = {"T2_base+D0": [_load(os.path.join(base_dir, "T2_P1c_-_n32_k%d_tol1e-10.npz" % k)) for k in range(4)]
              + [_load(os.path.join(outdir, "D0_k4.npz"))]}
    for nm in ("D1", "D2"):
        series[nm] = [_load(os.path.join(outdir, "%s_k%d.npz" % (nm, k))) for k in range(4)]
    for nm, S in series.items():
        bad = [s for _, _, s in S if s != "DONE"]
        if bad:
            res[nm] = {"word": "確かめられない（本が %s）" % bad[0]}
            continue
        R = _regions(32, S[-1][0])
        out_r = {}
        for reg, m in R.items():
            d = [float(np.abs(S[i][1][m] - S[i + 1][1][m]).max()) for i in range(len(S) - 1)]
            r = [d[i] / d[i + 1] if d[i + 1] > 0 else None for i in range(len(d) - 1)]
            if nm == "T2_base+D0":
                out_r[reg] = {"d": d, "ratios": r}
                continue
            r1, r2 = r[0], r[1]
            w = ("Δt の 1 次が残る" if r1 and r2 and 1.8 <= r1 <= 2.2 and 1.8 <= r2 <= 2.2 else
                 "Δt の 1 次が消える" if r1 and r2 and 3.5 <= r1 <= 4.5 and 3.5 <= r2 <= 4.5 else "読めない")
            out_r[reg] = {"d": d, "ratios": r, "word": w}
        res[nm] = out_r
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float)
    print("stage=done", json.dumps({nm: ({r: v.get("word", v.get("ratios")) for r, v in x.items()} if "word" not in x else x["word"])
                                    for nm, x in res.items() if isinstance(x, dict)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
