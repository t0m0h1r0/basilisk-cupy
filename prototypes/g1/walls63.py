"""#268 (G1; F 12-02): ONE wall-case diagnosis with the 6/3 staggered diagonal-norm SBP pair (prototypes/g1/sbp63.py:
Shashkin et al. 2025 app. A eqs. (90), (93), (96); the paper's free parameters (95); three readings fixed by the stated
order, see sbp63.py). Everything else as walls2.py's (i) (prototypes/g1/walls_sbp.py with the y operators replaced;
the border only at kx = 0). A DIAGNOSIS (docs/operations.md 2.2). Fixed and pushed before the run.
Runs (8 <= 10): space N = 16, 32, 64 at T/2048; premise N = 64 at T/4096; time N = 32 at T/16, 32, 64, 128.
  Estimate (one line): #467's premise change was 3e-6 of its error at N = 64; if the space error drops ~16x more here,
  the time error stays ~1e-10 against ~1e-6, still inside 1 %.
Check (F, as #467): every run's max |D q| <= 1e-12, otherwise the run is "無効" and its words "確かめられない（本が無効）".
Words (as #464 / #467): premise <= 1 %, slope 32 -> 64 >= 3.8 -> "空間 4 次（壁つき）", otherwise "空間 4 次ではない
  （壁つき）"; time: two ratios in [3.3, 4.7] -> "時間 2 次"; divergence: all runs <= 1e-12 -> "離散の発散ゼロ（丸め）".
  Recorded: the H-weighted l2 error and slopes, the errors near the walls / inside.
Prediction (A's, from the SBP theory, one line): diagonal-norm 6/3 -> interior 6, boundary 3, global s + 1 = 4 (l2, for
  first-order hyperbolic systems); here x is candidate (a) (4th order) and the viscosity Pade (4th order), so at most 4:
  the l2 slope near 4, the max slope 3-4 with no prediction of the word (it sits near the 3.8 line; weak);
  時間 2 次; 離散の発散ゼロ.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

from prototypes.g1 import sbp63
from prototypes.g1 import walls_sbp as WS

LINE = 1e-12
WS.ops = sbp63.ops                                        # walls_sbp.y_ops builds the y operators from this name


def main(out):
    runs = {}
    for n in (16, 32, 64):
        runs["n%d_T2048" % n] = WS.run(n, 2048)
    runs["n64_T4096"] = WS.run(64, 4096)
    for s_ in (16, 32, 64, 128):
        runs["n32_T%d" % s_] = WS.run(32, s_)
    bad = {k: r["div_max"] for k, r in runs.items() if r["div_max"] > LINE}

    def inv(keys):
        b = [k for k in keys if k in bad]
        return None if not b else "確かめられない（本が無効：発散 %s）" % ", ".join("%s %.2e" % (k, bad[k]) for k in b)
    ks = ["n16_T2048", "n32_T2048", "n64_T2048"]
    e = [runs[k]["error"] for k in ks]
    sl = [math.log2(e[k] / e[k + 1]) for k in range(2)]
    l2 = [runs[k]["error_l2H"] for k in ks]
    pr = abs(runs["n64_T2048"]["error"] - runs["n64_T4096"]["error"]) / runs["n64_T4096"]["error"]
    tk = ["n32_T%d" % s_ for s_ in (16, 32, 64, 128)]
    d = [float(max(np.abs(runs[tk[k]]["field"][c] - runs[tk[k + 1]]["field"][c]).max() for c in (0, 1))) for k in range(3)]
    rt = [d[0] / d[1], d[1] / d[2]]
    dv = max(r["div_max"] for r in runs.values())
    res = {"diagnosis": True, "operators": "6/3 SBP (Shashkin et al. 2025, (95))", "line_div": LINE, "invalid_runs": bad,
           "G_minus_Dcv": WS.y_ops(32)[-1],
           "space_errors": e, "space_slopes": sl, "l2H_errors": l2, "l2H_slopes": [math.log2(l2[k] / l2[k + 1]) for k in range(2)],
           "near_walls": [runs[k]["error_near_walls"] for k in ks], "interior": [runs[k]["error_interior"] for k in ks],
           "premise_rel_change": pr,
           "space_word": inv(ks + ["n64_T4096"]) or ("確かめられない（時間の誤差）" if pr > 0.01 else
                                                    "空間 4 次（壁つき）" if sl[-1] >= 3.8 else "空間 4 次ではない（壁つき）"),
           "time_differences": d, "time_ratios": rt,
           "time_word": inv(tk) or ("時間 2 次" if all(3.3 <= x <= 4.7 for x in rt) else "時間 2 次ではない"),
           "div_max": dv, "div_word": "離散の発散ゼロ（丸め）" if dv <= LINE else "離散の発散 %.2e" % dv,
           "runs": {k: {x: y for x, y in r.items() if x != "field"} for k, r in runs.items()}}
    with open(out, "w") as fh:
        json.dump(res, fh, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, ensure_ascii=False), flush=True)
    print("stage=done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
