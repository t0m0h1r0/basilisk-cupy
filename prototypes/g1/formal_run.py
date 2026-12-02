"""#268 G1: the FORMAL verification (note 163, second draft; C OK, E OK, F fixed on #469). Lines, words and runs as
note 163 sections 3-4; THIS COMMIT is the fixing commit, pushed before the run. Results are the formal G1 verification
for P (periodic) and W-s (slip walls); W-n (no-slip) waits for D's check of its viscous closure (F).

Runs (26): P-M1 space N = 32, 64, 128, 256 at T/32768, premise N = 256 at T/16384, time N = 64 at T/16..128;
           W-M1 space N = 32..256 at T/16384, premise N = 256 at T/8192, time N = 64 at T/16..128;
           P-M2 space at T/32768; W-M2 space at T/16384.
Checks: tool (GPU vs CPU, N = 16, 32, 64: rel <= 1e-10, else W is not read), border (W, N = 32..256: lambda <= 1e-12 and
        |C x| <= the div line), div per run (P 1e-12; W 1e-12 / 1e-12 / 3e-12 / 6e-12 at N = 32 / 64 / 128 / 256).
Space (per group and solution): s_i = log2(e(N_i) / e(N_{i+1})); premise (a) first: d = max |field(256, premise dt)
        - field(256, space dt)|, d/3 <= 0.01 e(256) (M2 uses its group's M1 premise: a point note 163 did not state;
        recorded as such); (b) |s3 - s2| <= 0.2 and s3 <= 4.3. Words: (a) fails -> "確かめられない（時間の誤差）";
        (a) holds, (b) fails -> "確かめられない（漸近の前）" (+ "打ち消しの可能性" if s3 > 4.3); both hold: s3 >= 3.8 ->
        "空間 4 次以上（<group>）", otherwise "空間 4 次ではない". An invalid run used -> "確かめられない（本が無効）".
Time: ratios d_k / d_{k+1} (two) in [3.3, 4.7] -> "時間 2 次", otherwise "時間 2 次ではない".
Divergence: every run under its line -> "離散の発散は丸めの程度"; otherwise the run is invalid.
Recorded: W's time-error estimate at T/16384 from N = 64's time runs vs from N = 256's premise; errors near the walls.
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

T32, T16 = 32768, 16384
LINE_W = {16: 1e-12, 32: 1e-12, 64: 1e-12, 128: 3e-12, 256: 6e-12}
LINE_P = 1e-12
NS = (32, 64, 128, 256)


def runs():
    out = []
    for sol in ("M1", "M2"):
        out += [("P", sol, n, T32) for n in NS] + [("W", sol, n, T16) for n in NS]
    out += [("P", "M1", 256, T16), ("W", "M1", 256, 8192)]
    out += [(g, "M1", 64, s) for g in ("P", "W") for s in (16, 32, 64, 128)]
    return out


def _name(g, sol, n, s):
    return "%s_%s_n%d_T%d" % (g, sol, n, s)


def _do(a):
    from prototypes.g1 import formal as F
    outdir, (g, sol, n, s) = a
    p = os.path.join(outdir, _name(g, sol, n, s))
    if os.path.exists(p + ".json"):
        return p
    r = (F.run_P if g == "P" else F.run_W)(n, s, sol)
    np.savez(p + ".tmp.npz", u=r["field"][0], v=r["field"][1])
    os.replace(p + ".tmp.npz", p + ".npz")
    with open(p + ".json.tmp", "w") as fh:
        json.dump({k: v for k, v in r.items() if k != "field"}, fh)
    os.replace(p + ".json.tmp", p + ".json")
    print("run=%s %.0fs" % (_name(g, sol, n, s), r["seconds"]), flush=True)
    return p


def read(outdir):
    from prototypes.g1 import formal as F
    R = {}
    for g, sol, n, s in runs():
        p = os.path.join(outdir, _name(g, sol, n, s))
        if os.path.exists(p + ".json"):
            R[(g, sol, n, s)] = json.load(open(p + ".json"))
            z = np.load(p + ".npz")
            R[(g, sol, n, s)]["field"] = (z["u"], z["v"])
    res = {"missing": [_name(*k) for k in runs() if k not in R]}
    line = lambda g, n: LINE_P if g == "P" else LINE_W[n]   # noqa: E731
    invalid = {_name(*k): r["div_max"] for k, r in R.items() if r["div_max"] > line(k[0], k[2])}
    res["invalid"] = invalid
    chk = json.load(open(os.path.join(outdir, "checks.json"))) if os.path.exists(os.path.join(outdir, "checks.json")) else None
    res["checks"] = chk
    tool_ok = bool(chk and all(v["ok"] for v in chk["tool"].values()))
    border_ok = bool(chk and all(v["lambda_max"] <= 1e-12 and v["Cx_max"] <= LINE_W[int(n)] for n, v in chk["border"].items()))
    res["tool_word"] = "道具が一致" if tool_ok else "道具が一致しない（W を読まない）"
    res["border_word"] = "縁取りは kx = 0 だけ" if border_ok else "縁取りの確かめを外れた（W の全ての本を無効）"
    dif = lambda a, b: float(max(np.abs(a[q] - b[q]).max() for q in (0, 1)))  # noqa: E731
    prem = {}
    for g, sp, pdt in (("P", T32, T16), ("W", T16, 8192)):
        a, b = R.get((g, "M1", 256, sp)), R.get((g, "M1", 256, pdt))
        if a and b:
            d = dif(a["field"], b["field"])
            prem[g] = {"d": d, "d_over_3": d / 3, "e256": a["error"], "ok": bool(d / 3 <= 0.01 * a["error"]),
                       "invalid": any(_name(g, "M1", 256, x) in invalid for x in (sp, pdt))}
    res["premise_a"] = prem
    for g, sp in (("P", T32), ("W", T16)):
        for sol in ("M1", "M2"):
            key = "%s_%s" % (g, sol)
            ks = [(g, sol, n, sp) for n in NS]
            if any(k not in R for k in ks) or g not in prem:
                res[key] = {"word": "確かめられない（本が欠けている）"}
                continue
            e = [R[k]["error"] for k in ks]
            s = [math.log2(e[i] / e[i + 1]) for i in range(3)]
            pa, pb = prem[g], (abs(s[2] - s[1]) <= 0.2 and s[2] <= 4.3)
            bad = [_name(*k) for k in ks if _name(*k) in invalid] + (["premise"] if pa["invalid"] else [])
            if g == "W" and not (tool_ok and border_ok):
                w = "確かめられない（道具・縁取りの確かめ）"
            elif bad:
                w = "確かめられない（本が無効：%s）" % ", ".join(bad)
            elif not pa["ok"]:
                w = "確かめられない（時間の誤差）"
            elif not pb:
                w = "確かめられない（漸近の前）" + ("：打ち消しの可能性" if s[2] > 4.3 else "")
            else:
                w = ("空間 4 次以上（%s）" % ("周期" if g == "P" else "滑り壁")) if s[2] >= 3.8 else "空間 4 次ではない"
            res[key] = {"errors": e, "slopes": s, "premise_a_from": "%s_M1" % g, "premise_b": bool(pb), "word": w,
                        "near_walls": [R[k].get("error_near_walls") for k in ks] if g == "W" else None}
        tk = [(g, "M1", 64, x) for x in (16, 32, 64, 128)]
        if all(k in R for k in tk):
            d = [dif(R[tk[i]]["field"], R[tk[i + 1]]["field"]) for i in range(3)]
            rt = [d[0] / d[1], d[1] / d[2]]
            bad = [_name(*k) for k in tk if _name(*k) in invalid]
            if g == "W" and not (tool_ok and border_ok):
                tw = "確かめられない（道具・縁取りの確かめ）"
            else:
                tw = ("確かめられない（本が無効）" if bad else "時間 2 次" if all(3.3 <= x <= 4.7 for x in rt) else "時間 2 次ではない")
            res["%s_time" % g] = {"differences": d, "ratios": rt, "word": tw}
            if g == "W" and "W" in prem:
                res["W_time_error_N_dependence"] = {"from_n64_time_runs_at_T16384": d[2] / 3 * (128 / T16) ** 2,
                                                    "from_n256_premise_at_T16384": prem["W"]["d_over_3"]}
    res["div_max"] = {_name(*k): r["div_max"] for k, r in R.items()}
    res["div_word"] = ("離散の発散は丸めの程度" if not invalid and not res["missing"] else
                       "確かめられない（欠け）" if not invalid else "無効の本がある")
    return res


def main(argv):
    from concurrent.futures import ProcessPoolExecutor
    outdir = argv[1]
    os.makedirs(outdir, exist_ok=True)
    if argv[0] == "run":
        from prototypes.g1 import formal as F
        cp = os.path.join(outdir, "checks.json")
        if not os.path.exists(cp):
            chk = {"tool": F.tool_check(), "border": {str(n): F.border_check(n, "W") for n in NS}}
            json.dump(chk, open(cp, "w"), default=float)
            print("stage=checks", flush=True)
        jobs = [(outdir, k) for k in runs()]
        pj = sorted([j for j in jobs if j[1][0] == "P"], key=lambda j: -(j[1][2] ** 2) * j[1][3])
        wj = sorted([j for j in jobs if j[1][0] == "W"], key=lambda j: -(j[1][2] ** 2) * j[1][3])
        with ProcessPoolExecutor(int(os.environ.get("WORKERS", "6"))) as ex:
            fut = ex.map(_do, pj)
            for j in wj:                                  # the GPU runs in this process, one at a time
                _do(j)
            list(fut)
    res = read(outdir)
    with open(argv[2], "w") as fh:
        json.dump(res, fh, ensure_ascii=False, default=float)
    print("stage=done", json.dumps({k: v.get("word") for k, v in res.items() if isinstance(v, dict) and "word" in v},
                                   ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
