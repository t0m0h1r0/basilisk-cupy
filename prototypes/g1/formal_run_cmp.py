"""#268 / #469 G1: the FORMAL verification's added runs -- y COMPACT (D's S-acc pair, prototypes/g1/compact_y.py), F fixed
note 163 section 8 on #469. THIS COMMIT is the fixing commit, pushed before the run. The lines and words are note 163's
section 4 (as formal_run.py) with W's divergence lines (the compact calibration: g1_walls_compact_calibration.json).
Claim's words: "x は CCD 型の随伴の対（候補 (a)）、y はコンパクトな SBP の閉じ方（D の係数、S-acc）". What each group checks
(C's minor 3): Wc-s checks the compact D, G with the mirror Pade viscosity (as W-s); D's L_u = D G closure is checked by
Wc-n only.
Runs (17): Wc-s M1 N = 32, 64, 128, 256 at T/16384, premise N = 256 at T/8192, time N = 64 at T/16..128; Wc-s M2 space
  (premise borrowed from Wc-s M1); Wc-n space (premise borrowed from Wc-s M1). GPU, one at a time.
Checks before the runs: the tool (GPU vs numpy, N = 16, 32, 64 per wall: rel <= 1e-10), the border (lambda <= 1e-12 and
  |C x| <= the line, N = 32..256, no-slip build) -- failing -> the group's words "確かめられない（道具・縁取りの確かめ）".
Words: as formal_run.read (premise (a) d/3 <= 0.01 e(256) first; (b) |s3 - s2| <= 0.2 and s3 <= 4.3; s3 >= 3.8 ->
  "空間 4 次以上（<壁>、コンパクト）"); time ratios in [3.3, 4.7] -> "時間 2 次"; a run above its div line is invalid.
Predictions (note 163 section 8): Wc-n "空間 4 次以上（粘着壁、コンパクト）"; Wc-s "確かめられない（漸近の前）"; 時間 2 次; 発散は丸め.
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

NS = (32, 64, 128, 256)
LINE = {16: 1e-12, 32: 1e-12, 64: 1e-12, 128: 3e-12, 256: 6e-12}


def runs():
    out = [("slip", "M1", n, 16384) for n in NS] + [("slip", "M1", 256, 8192)]
    out += [("slip", "M1", 64, s) for s in (16, 32, 64, 128)]
    out += [("slip", "M2", n, 16384) for n in NS] + [("noslip", "-", n, 16384) for n in NS]
    return out


def _name(r):
    return "Wc_%s_%s_n%d_T%d" % r


def checks():
    from prototypes.g1 import walls_cmp as W
    out = {"tool": {}, "border": {}}
    for wall in ("slip", "noslip"):
        for n in (16, 32, 64):
            a, b = W.run(n, 8, wall, "cupy"), W.run(n, 8, wall, "numpy")
            out["tool"]["%s_n%d" % (wall, n)] = max(float(np.abs(a["field"][q] - b["field"][q]).max() /
                                                         np.abs(b["field"][q]).max()) for q in (0, 1))
    for n in NS:
        inv, C = W.build(n, 0.01, "noslip")
        m = 2 * n - 1
        rng = np.random.default_rng(0)
        lam, res = 0.0, 0.0
        for k in range(n):
            x = inv[k] @ np.concatenate([rng.standard_normal(m), np.zeros(n + 1)])
            lam, res = max(lam, abs(x[-1])), max(res, float(np.abs(C[k] @ x[:m]).max()))
        out["border"][str(n)] = {"lambda": lam, "Cx": res}
    out["ok"] = bool(all(v <= 1e-10 for v in out["tool"].values()) and
                     all(v["lambda"] <= 1e-12 and v["Cx"] <= LINE[int(n)] for n, v in out["border"].items()))
    return out


def main(argv):
    from prototypes.g1 import walls_cmp as W
    outdir, out = argv[0], argv[1]
    os.makedirs(outdir, exist_ok=True)
    cp = os.path.join(outdir, "checks.json")
    if not os.path.exists(cp):
        json.dump(checks(), open(cp, "w"), default=float)
        print("stage=checks", flush=True)
    chk = json.load(open(cp))
    R = {}
    for r in sorted(runs(), key=lambda r: -(r[2] ** 2) * r[3]):
        p = os.path.join(outdir, _name(r))
        if not os.path.exists(p + ".npz"):
            wall, sol, n, s = r
            x = W.run(n, s, wall, sol=sol if wall == "slip" else "M1")
            np.savez(p + ".npz", u=x["field"][0], v=x["field"][1])
            json.dump({k: v for k, v in x.items() if k != "field"}, open(p + ".json", "w"))
            print("run=%s %.0fs" % (_name(r), x["seconds"]), flush=True)
        z = np.load(p + ".npz")
        R[r] = dict(json.load(open(p + ".json")), field=(z["u"], z["v"]))
    invalid = {_name(k): v["div_max"] for k, v in R.items() if v["div_max"] > LINE[k[2]]}
    dif = lambda a, b: float(max(np.abs(a[q] - b[q]).max() for q in (0, 1)))   # noqa: E731
    d = dif(R[("slip", "M1", 256, 16384)]["field"], R[("slip", "M1", 256, 8192)]["field"])
    e256 = R[("slip", "M1", 256, 16384)]["error"]
    prem = {"d": d, "d_over_3": d / 3, "e256": e256, "ok": bool(d / 3 <= 0.01 * e256)}
    res = {"checks": chk, "invalid": invalid, "premise_a": prem}
    for key, wall, sol, word in (("Wc-s_M1", "slip", "M1", "滑り壁"), ("Wc-s_M2", "slip", "M2", "滑り壁"),
                                 ("Wc-n", "noslip", "-", "粘着壁")):
        ks = [(wall, sol, n, 16384) for n in NS]
        e = [R[k]["error"] for k in ks]
        s = [math.log2(e[i] / e[i + 1]) for i in range(3)]
        pb = abs(s[2] - s[1]) <= 0.2 and s[2] <= 4.3
        okp = prem["ok"] if key == "Wc-s_M1" else bool(prem["d_over_3"] <= 0.01 * e[3])
        bad = [_name(k) for k in ks if _name(k) in invalid]
        if not chk["ok"]:
            w = "確かめられない（道具・縁取りの確かめ）"
        elif bad:
            w = "確かめられない（本が無効：%s）" % ", ".join(bad)
        elif not okp:
            w = "確かめられない（時間の誤差）"
        elif not pb:
            w = "確かめられない（漸近の前）" + ("：打ち消しの可能性" if s[2] > 4.3 else "")
        else:
            w = "空間 4 次以上（%s、コンパクト）" % word if s[2] >= 3.8 else "空間 4 次ではない"
        res[key] = {"errors": e, "slopes": s, "premise_a_from": "Wc-s_M1", "premise_b": bool(pb),
                    "near_walls": [R[k]["error_near_walls"] for k in ks], "word": w}
    tk = [("slip", "M1", 64, x) for x in (16, 32, 64, 128)]
    dd = [dif(R[tk[i]]["field"], R[tk[i + 1]]["field"]) for i in range(3)]
    rt = [dd[0] / dd[1], dd[1] / dd[2]]
    res["time"] = {"differences": dd, "ratios": rt, "word": "確かめられない（道具・縁取りの確かめ）" if not chk["ok"] else
                   "確かめられない（本が無効）" if any(_name(k) in invalid for k in tk) else
                   "時間 2 次" if all(3.3 <= x <= 4.7 for x in rt) else "時間 2 次ではない"}
    res["div_max"] = max(v["div_max"] for v in R.values())
    res["div_word"] = "離散の発散は丸めの程度" if not invalid else "無効の本がある"
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float)
    print("stage=done", json.dumps({k: v["word"] for k, v in res.items() if isinstance(v, dict) and "word" in v},
                                   ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
