"""#180 G2a (F 7355027569 after #511's G-i "読めない：道具（床・漸近）を先に"): T2 (P1c, time-aligned) at N = 64 and 128
run again with the FLOOR LOWERED -- the solver tolerance 1e-12 for the runs and 1e-13 for the floor runs (#511: 1e-10 and
1e-11). A diagnosis. Fixed and pushed BEFORE the run; run after C / E OK and F's go.

Runs (prototypes/mac_v3/v5c_t2_n128.py's, the tolerances changed): N = 64, 128; k = 0..3 at tol 1e-12 (dt = T/(148 2^k));
  the floor runs k = 3 at tol 1e-13. 10 runs. All four k are run again, not only k = 2, 3: the dossier gate requires the
  same tolerance within a group (tol is not a free name of the plan), and a group mixing 1e-10 and 1e-12 would put the
  old floor (~3e-6) into d_1 = q_1 - q_2.
Tool rows (read first; any false -> "読めない：道具を先に"; v5c_t2_n128's rows): (T1) every run DONE, end time T to 1e-12,
  the samples aligned; (T4) each floor run through the gate with its group's k = 3 run (only tol differs); (T3) the
  dossier gate per region. T0 / T2 (#499's reuse and reproduction) do not apply: N = 64 is run here at another tolerance.
  Recorded beside (not a gate): per run, max |q(tol 1e-12) - q(#511, tol 1e-10)| -- the size of the old tolerance's part.
Reading (fixed; #493 5.4's words and lines unchanged, no new word; F 7355027569's two questions):
  (i)  per region and N: does the finest difference d_2 = max |q_2 - q_3| exceed 30 x the new floor (noise_floor of the
       k = 3 run and the floor run)? -> "床を超える" / "床を超えない";
  (ii) for the regions where both N exceed it: the dt-direction ratios d_0/d_1, d_1/d_2 per N and the grid-direction
       ratio d_k(64)/d_k(128) (k = 0, 1, 2) -- numbers, not words;
  the words: (i) and (ii) of v5c_t2_n128 (grid_word per N, classify N = 64 -> 128, through the gate) and its fixed branch
  G-i .. G-iv (F その 36's: (a) is not 成立). If the branch is G-i again, F takes it to B (F 7355027569).
Usage: python -m prototypes.mac_v3.v5c_t2_floor <outdir> <out.json> <dir of #511's runs>
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

from prototypes.mac_v3 import v5c_t2_n128 as M

TOL, TOL_FLOOR = 1e-12, 1e-13
OLD_TOL = 1e-10


def _set():
    M.TOL, M.TOL_FLOOR = TOL, TOL_FLOOR


def floor_rows(res):
    """(i) and (ii) from the record of M.read."""
    out = {}
    for reg, r in res["T2"]["regions"].items():
        if "differences" not in r:
            out[reg] = {"floor": "領域が小さい"}
            continue
        row = {}
        for n in M.NS:
            d = r["differences"][str(n)]
            fl = r["floors"][str(n)]
            row[str(n)] = {"d2": d[2], "30_floor": 30.0 * fl,
                           "floor": "床を超える" if d[2] > 30.0 * fl else "床を超えない",
                           "dt_ratios": [d[0] / d[1] if d[1] > 0 else None, d[1] / d[2] if d[2] > 0 else None]}
        both = all(row[str(n)]["floor"] == "床を超える" for n in M.NS)
        row["grid_ratios"] = r["ratio_64_over_128"] if both else None
        out[reg] = row
    return out


def old_tolerance_part(outdir, old):
    out = {}
    for r in M.runs():
        if r[5] != TOL:
            continue
        new = M._load(outdir, r)
        o = M._load(old, r[:5] + (OLD_TOL,))
        out[M.R._name(r)] = None if (new is None or o is None) else float(np.abs(new["q"] - o["q"]).max())
    return out


def not_done(outdir):
    out = []
    for r in M.runs():
        x = M._load(outdir, r)
        if x is None or x["status"] != "DONE":
            out.append({"run": M.R._name(r), "status": None if x is None else x["status"]})
    return out


def main(argv):
    from concurrent.futures import ProcessPoolExecutor
    _set()
    outdir, out, old = argv[0], argv[1], argv[2]
    os.makedirs(outdir, exist_ok=True)
    jobs = sorted([(outdir, r) for r in M.runs()], key=lambda a: -(a[1][3] ** 2) * 2 ** a[1][4] / a[1][5] ** 0.01)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "10"))) as ex:
        list(ex.map(M._do, jobs))
    res = M.read(outdir, outdir, "fresh")
    res["tol"] = {"runs": TOL, "floor_runs": TOL_FLOOR}
    res["floor_rows"] = floor_rows(res) if "T2" in res else None
    res["old_tolerance_part"] = old_tolerance_part(outdir, old)
    res["not_done"] = not_done(outdir)          # E's minor on #521: the names of the runs not DONE
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float)
    print("stage=done", json.dumps({"T2": (res.get("T2") or {}).get("word"), "branch": res.get("branch"),
                                    "floor": {k: {n: v[n]["floor"] for n in map(str, M.NS)} if "64" in v else v
                                              for k, v in (res.get("floor_rows") or {}).items()}},
                                   ensure_ascii=False, default=float), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
