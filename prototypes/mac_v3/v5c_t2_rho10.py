"""#180 G2a (B's decision, F 20:17 on #180): a DIAGNOSIS, not a row's verdict -- T2 with the density ratio lowered to 10.
Fixed and pushed BEFORE the run (the prediction below); run after C's OK and F's go.

Runs (prototypes/mac_v3/v5c_t2_n128.py's, only the density ratio changed): Y5 moving, P1c with K-A, uniform viscosity
  (the T2 pair, unchanged), the density ratio 10 (rho = (1, 0.1); y5_run(ratio=10) uses the exact solution of that pair;
  its period equals T2's, T = 0.5747126436781609, so m0 = 148 as in T2); dt = T / (148 2^k), k = 0..3, tol 1e-10;
  floors k = 3 at tol 1e-11; N = 32, 64. 10 runs.
Gate and tool rows: v5c_t2_n128's (read with n64 = "fresh": T0 / T2 of #499 do not apply): (T1) every run DONE, the
  end time T to 1e-12, the samples aligned; (T4) each floor run through the gate with its group's k = 3 run; (T3) the
  dossier gate per region (plan within: free dt, steps, dt * steps = T, the complete dt column, required S1V3 / P1c /
  KA; between the grids: free N, dt, steps). The controls are #499's (PC (a), NC1 INVALID, NC2 (b), on the same path and
  code; not run again).
Prediction (fixed before the run; C's formula for s with r = 10, V = 0.778, F 20:17): s = 0.97, 0.48, 0.24, 0.12 at
  N = 32 and 1.93, 0.97, 0.48, 0.24 at N = 64 (all s <~ 3). If the s mechanism is the main source, the dt-direction
  ratio approaches 4 (the words on the (0) / (a) side); if the one-step transport error (#514's h^q F(C)) is the main
  source, the ratio stays 2 at ratio 10 too (the (b) side).
Reading (fixed; #493 5.4's words and lines, no new word): per region (重い相の内部・軽い相の内部・帯) the classify word
  N = 32 -> 64 through the gate, its class by v5c_t2_n128.rclass ((0) / (a) / 残る / 床より小さい / 定まらない /
  確かめられない（門）); the grid word per N; the dt-direction ratios d_0/d_1, d_1/d_2 per N (numbers). Exhaustive, in order:
    (R-i)   any tool row false, or any region 定まらない / 確かめられない（門） / 領域が小さい -> "読めない"
    (R-ii)  every region (0), (a) or 床より小さい, at least one (0) or (a)
            -> "s の機構の側（Δt の向きの比が 4 に近づく）"
    (R-iii) every region 残る or 床より小さい, at least one 残る
            -> "輸送の 1 ステップの誤差の側（比が 2 のまま）"
    (R-iv)  otherwise (the regions split between the two sides, or every region 床より小さい)
            -> "読めない（領域で割れる・または全て床より小さい。領域を併記）"
  F 20:17: if the ratio stays first order at ratio 10 (R-iii), the s mechanism is not written as the prototype's main
  source.
Usage: python -m prototypes.mac_v3.v5c_t2_rho10 <outdir> <out.json>
"""

from __future__ import annotations

import json
import os
import sys

from prototypes.mac_v3 import v5c_t2_n128 as M

NS = (32, 64)
RATIO = 10.0
PREDICTED_S = {32: (0.97, 0.48, 0.24, 0.12), 64: (1.93, 0.97, 0.48, 0.24)}


def _set():
    M.NS, M.RATIO = NS, RATIO


def branch(cls, tools_ok):
    v = [cls[k] for k in M.REGIONS]
    if not tools_ok or any(x in ("定まらない", "確かめられない（門）", "領域が小さい") for x in v):
        return "R-i", "読めない"
    if all(x in ("(0)", "(a)", "床より小さい") for x in v) and any(x in ("(0)", "(a)") for x in v):
        return "R-ii", "s の機構の側（Δt の向きの比が 4 に近づく）"
    if all(x in ("残る", "床より小さい") for x in v) and "残る" in v:
        return "R-iii", "輸送の 1 ステップの誤差の側（比が 2 のまま）"
    return "R-iv", "読めない（領域で割れる・または全て床より小さい。領域：%s）" % "・".join(
        "%s %s" % (k, cls[k]) for k in M.REGIONS)


def read(outdir):
    res = M.read(outdir, outdir, "fresh")
    if "T2" not in res:
        res["rho10_branch"] = ("R-i", "読めない（本が欠けている）")
        return res
    regs = res["T2"]["regions"]
    cls = {k: (v["ii_class"] if "ii_class" in v else v["rw"]) for k, v in regs.items()}
    tools_ok = all(res["tool"][k]["ok"] for k in ("T1", "T4"))
    dt_ratios = {k: {str(n): [d[0] / d[1] if d[1] > 0 else None, d[1] / d[2] if d[2] > 0 else None]
                     for n, d in ((n, v["differences"][str(n)]) for n in NS)}
                 for k, v in regs.items() if "differences" in v}
    res["rho10"] = {"ratio": RATIO, "N": list(NS), "classes": cls, "dt_ratios": dt_ratios,
                    "predicted_s": {str(n): list(s) for n, s in PREDICTED_S.items()}}
    res["rho10_branch"] = branch(cls, tools_ok)
    return res


def main(argv):
    from concurrent.futures import ProcessPoolExecutor
    _set()
    outdir, out = argv[0], argv[1]
    os.makedirs(outdir, exist_ok=True)
    jobs = sorted([(outdir, r) for r in M.runs()], key=lambda a: -(a[1][3] ** 2) * 2 ** a[1][4] / a[1][5] ** 0.01)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "10"))) as ex:
        list(ex.map(M._do, jobs))
    res = read(outdir)
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float)
    print("stage=done", json.dumps({"T2": (res.get("T2") or {}).get("word"), "branch": res.get("rho10_branch"),
                                    "classes": (res.get("rho10") or {}).get("classes")},
                                   ensure_ascii=False, default=float), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
