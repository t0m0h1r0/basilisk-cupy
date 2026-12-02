"""#268 (G1; F 12-02: the rerun as ONE new diagnosis, 10 runs): the wall case with the sum-phi border only at kx = 0
(A's error in #464 and in the first SBP run: g1_walls_sbp_first.json), for
  (i)  the literature's 4/2 staggered SBP pair along y (prototypes/g1/walls_sbp.py, C's table): 8 runs as #464
       (space N = 16, 32, 64 at T/2048; premise N = 64 at T/4096; time N = 32 at T/16, 32, 64, 128);
  (ii) #464's closure (prototypes/g1/walls.py, fixed the same way): the minimum for the comparison, 2 runs (space
       N = 32, 64 at T/2048). Its premise is taken from (i)'s (assumption, not checked: the time error hardly depends on
       the y closure; #464's premise change was 3.8e-8).
THE CHECK THAT CATCHES THE ERROR (F's item 1): every run records max |D q| over all its steps; a run above 1e-12 is
"無効" and every word that uses it becomes "確かめられない（本が無効：発散 <value>）".
Words (as #464) space: premise <= 1 %, slope 32 -> 64 >= 3.8 -> "空間 4 次（壁つき）", otherwise "空間 4 次ではない（壁つき）";
       time: two ratios in [3.3, 4.7] -> "時間 2 次"; divergence: all runs <= 1e-12 -> "離散の発散ゼロ（丸め）".
       Recorded: the H-weighted l2 error and slopes for (i), the errors near the walls / inside.
Prediction (A's, from the SBP theory, one line): (i) diagonal-norm 4/2 = interior 4, boundary 2, global s + 1 = 3 ->
       "空間 4 次ではない（壁つき）", the max slope 2-3, the l2 slope near 3 (weak); 時間 2 次; 発散ゼロ.
       (ii) as #464 (slope near 1; weak: #464's values include the border's error, of unknown size).
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

from prototypes.g1 import walls as W0
from prototypes.g1 import walls_sbp as WS

LINE = 1e-12


def _strip(r):
    return {k: v for k, v in r.items() if k != "field"}


def main(out):
    runs = {}
    for n in (16, 32, 64):
        runs["i_n%d_T2048" % n] = WS.run(n, 2048)
    runs["i_n64_T4096"] = WS.run(64, 4096)
    for s_ in (16, 32, 64, 128):
        runs["i_n32_T%d" % s_] = WS.run(32, s_)
    for n in (32, 64):
        runs["ii_n%d_T2048" % n] = W0.run(n, 2048)
    bad = {k: r["div_max"] for k, r in runs.items() if r["div_max"] > LINE}

    def inv(keys):
        b = [k for k in keys if k in bad]
        return None if not b else "確かめられない" + "（本が無効：発散 %s）" % ", ".join("%s %.2e" % (k, bad[k]) for k in b)

    res = {"diagnosis": True, "line_div": LINE, "invalid_runs": bad, "runs": {k: _strip(r) for k, r in runs.items()}}
    ks = ["i_n16_T2048", "i_n32_T2048", "i_n64_T2048"]
    e = [runs[k]["error"] for k in ks]
    sl = [math.log2(e[k] / e[k + 1]) for k in range(2)]
    pr = abs(runs["i_n64_T2048"]["error"] - runs["i_n64_T4096"]["error"]) / runs["i_n64_T4096"]["error"]
    l2 = [runs[k]["error_l2H"] for k in ks]
    res["i"] = {"space_errors": e, "space_slopes": sl, "l2H_slopes": [math.log2(l2[k] / l2[k + 1]) for k in range(2)],
                "near_walls": [runs[k]["error_near_walls"] for k in ks], "interior": [runs[k]["error_interior"] for k in ks],
                "premise_rel_change": pr}
    res["i"]["space_word"] = inv(ks + ["i_n64_T4096"]) or ("確かめられない（時間の誤差）" if pr > 0.01 else
                                                          "空間 4 次（壁つき）" if sl[-1] >= 3.8 else "空間 4 次ではない（壁つき）")
    tk = ["i_n32_T%d" % s_ for s_ in (16, 32, 64, 128)]
    d = [float(max(np.abs(runs[tk[k]]["field"][c] - runs[tk[k + 1]]["field"][c]).max() for c in (0, 1))) for k in range(3)]
    rt = [d[0] / d[1], d[1] / d[2]]
    res["i"].update(time_differences=d, time_ratios=rt,
                    time_word=inv(tk) or ("時間 2 次" if all(3.3 <= x <= 4.7 for x in rt) else "時間 2 次ではない"))
    k2 = ["ii_n32_T2048", "ii_n64_T2048"]
    e2 = [runs[k]["error"] for k in k2]
    s2 = math.log2(e2[0] / e2[1])
    res["ii"] = {"space_errors": e2, "space_slope": s2, "near_walls": [runs[k]["error_near_walls"] for k in k2],
                 "interior": [runs[k]["error_interior"] for k in k2],
                 "space_word": inv(k2) or ("確かめられない（時間の誤差）" if pr > 0.01 else
                                           "空間 4 次（壁つき）" if s2 >= 3.8 else "空間 4 次ではない（壁つき）")}
    dv = max(r["div_max"] for r in runs.values())
    res["div_max"], res["div_word"] = dv, ("離散の発散ゼロ（丸め）" if dv <= LINE else "離散の発散 %.2e" % dv)
    with open(out, "w") as fh:
        json.dump(res, fh, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("i", "ii", "div_max", "div_word", "invalid_runs")}, ensure_ascii=False), flush=True)
    print("stage=done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
