"""#268 G1 W-n (no-slip; F 12-02 on #468: the same lines as P and W-s, an added set of runs in the background). The
fixing commit of W-n, pushed before the run. Tools: prototypes/g1/formal_wn.py (design/268 8's closure, note 163's
third-draft solution).
Runs (4): N = 32, 64, 128, 256 at T/16384 (GPU).
Checks before the runs (formal_wn.checks): g = g' = 0 at the walls; H_c L_u, H_v L_v symmetric (rel <= 1e-12) with
  negative eigenvalues; GPU vs numpy (N = 16, 32: rel <= 1e-10); the border lambda (N = 32) <= 1e-12. Any failing -> W-n
  is not read ("確かめられない（確かめ）").
Divergence lines as W (1e-12 / 1e-12 / 3e-12 / 6e-12 at N = 32 / 64 / 128 / 256); a run above is invalid.
Space: s_i as note 163; premise (a): W-s M1's (the formal run's N = 256 premise; W-n has no premise run -- the same rule
  as M2, recorded); (b) |s3 - s2| <= 0.2 and s3 <= 4.3; s3 >= 3.8 -> "空間 4 次以上（粘着壁）", otherwise "空間 4 次ではない";
  words for failures as note 163.
Prediction (design/268 8.2's reading, A's weak): the no-slip total order = the boundary order + 1 = 4 for the 6/3 pair;
  the max slope near 4; whether premise (b) holds: no prediction (W-s's diagnosis rose to 4.9).
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

NS = (32, 64, 128, 256)
LINE_W = {32: 1e-12, 64: 1e-12, 128: 3e-12, 256: 6e-12}
STEPS = 16384


def main(argv):
    from prototypes.g1 import formal_wn as W
    outdir, formal_out, out = argv[1], argv[2], argv[3]
    os.makedirs(outdir, exist_ok=True)
    cp = os.path.join(outdir, "checks.json")
    if not os.path.exists(cp):
        json.dump(W.checks(), open(cp, "w"), default=float)
        print("stage=checks", flush=True)
    chk = json.load(open(cp))
    ok_chk = (max(chk["g_walls"]) <= 1e-15 and all(v["Hc_Lu"] <= 1e-12 and v["Hv_Lv"] <= 1e-12 and v["max_eig_Lu"] < 0
                                                    and v["max_eig_Lv"] < 0 for k, v in chk.items() if k.startswith("sym"))
              and all(chk[k] <= 1e-10 for k in chk if k.startswith("gpu_vs")) and chk["border_lambda_n32"] <= 1e-12)
    R = {}
    for n in sorted(NS, reverse=True):
        p = os.path.join(outdir, "Wn_n%d_T%d.json" % (n, STEPS))
        if not os.path.exists(p):
            r = W.run(n, STEPS)
            json.dump({k: v for k, v in r.items() if k != "field"}, open(p + ".tmp", "w"))
            os.replace(p + ".tmp", p)
            print("run=Wn_n%d %.0fs" % (n, r["seconds"]), flush=True)
        R[n] = json.load(open(p))
    invalid = {n: R[n]["div_max"] for n in NS if R[n]["div_max"] > LINE_W[n]}
    e = [R[n]["error"] for n in NS]
    s = [math.log2(e[i] / e[i + 1]) for i in range(3)]
    fr = json.load(open(formal_out)) if os.path.exists(formal_out) else {}
    pa = fr.get("premise_a", {}).get("W")
    pb = abs(s[2] - s[1]) <= 0.2 and s[2] <= 4.3
    if not ok_chk:
        w = "確かめられない（確かめ）"
    elif invalid:
        w = "確かめられない（本が無効：%s）" % invalid
    elif pa is None:
        w = "確かめられない（前提 (a) の記録が無い）"
    elif pa.get("invalid") or not pa["ok"]:
        w = "確かめられない（時間の誤差）"
    elif not pb:
        w = "確かめられない（漸近の前）" + ("：打ち消しの可能性" if s[2] > 4.3 else "")
    else:
        w = "空間 4 次以上（粘着壁）" if s[2] >= 3.8 else "空間 4 次ではない"
    res = {"checks": chk, "checks_ok": bool(ok_chk), "errors": e, "slopes": s, "premise_a_from": "W_M1 (formal run)",
           "premise_a": pa, "premise_b": bool(pb), "near_walls": [R[n]["error_near_walls"] for n in NS],
           "div_max": {n: R[n]["div_max"] for n in NS}, "invalid": invalid, "word": w,
           "seconds": {n: R[n]["seconds"] for n in NS}}
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float)
    print("stage=done", json.dumps({"word": w, "slopes": s}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
