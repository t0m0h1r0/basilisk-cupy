"""#180 P1c (design/180_r2_p1c_carried_base.md section 5, PR #493 merged; F 12-02: the stability row FIRST) -- the
FIXED runner of P1c's formal runs. THIS COMMIT is the fixing commit, pushed before the run. The words and lines are
V-5b's (note 164, third draft; prototypes/mac_v3/v5b_run.read), reused; the K-A / P1b T1-T3 values are V-5b's records
(docs/figures/v5b_p1b.json, v5b_t3.json: the same code paths for those forms).

Stage 0 (tools, spec 5.3): (i) the uniform flow (v5.free_stream, drop, N = 32, ratios 1e3, 1e6) with P1c: max |p_P - p_b|
  <= 1e-10 and the stream kept (10 r eps); (ii) Y5 moving N = 32 uniform_mu with P1c: the momentum <= 1e-9; (iii) single
  phase T1 path (i) N = 32: |P1c - P1cA| at dt = T/64 and T/128, the ratio in [3, 5] (O(tau^2 nu)); the time-tap
  (P1c against EXPECTED_P1B, TT-3). A failing tool row -> nothing else is read ("確かめられない（道具）").
Stage A (the stability row, spec 5.4; F: first): Y5's shape (density ratio r, viscosity ratio 55), N = 32, moving,
  r = 1e3, 1e4, 1e5, 1e6 x dtN = 0.125, 0.25, forms P1c, P1b, K-A (24 runs). Word: the count c of the pairs where K-A
  and P1b are both DONE; c >= 4 and P1c DONE in all of them -> "K-A・P1b より崩れない"; c >= 4 and P1c fails in one ->
  "P1c は高い密度比で不安定（崩れる組を列挙）" -> stop (T1-T3 NOT run), to F; c < 4 -> "確かめられない（比べられる組が少ない）"
  -> stop, to F. Recorded: each run's status and the max speed ratio.
Stage B (only after "K-A・P1b より崩れない"): T1 P1c paths (i), (ii), N = 64, 128, dt = T/64 / 2^k (16 + floors 4);
  T2 P1c (N = 32, 64; 8 + floors 2); T3 P1c record row (8 + floors 2); the reserve (A) P1cA on T1 path (i) (8 + floors 2).
  Words as v5b_run.read / v5b_t3.read; predictions (spec 5.4): T1 (0) or (a) (medium); T2 all three regions (0) or (a)
  (weak-medium); T3 none; (A) the same type as P1c on T1 (i).
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

from prototypes.mac_v3 import v5b_run as R

T = 0.25
RATIOS_A, DTNS_A = (1e3, 1e4, 1e5, 1e6), (0.125, 0.25)


def stage0():
    from prototypes.mac_v3 import p1b, timetap
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.p1b import default_form
    from prototypes.mac_v3.stage1 import y5_run
    from prototypes.mac_v3.v5 import free_stream
    from prototypes.mac_v3.y0 import y011_run
    out = {}
    for r in (1e3, 1e6):
        p1b.STATS["dp_max"] = 0.0
        with default_ka(), default_form("P1c"):
            fs = free_stream(n=32, ratio=r, shape="drop")
        line = 10 * r * 2.220446049250313e-16
        out["i_r%g" % r] = {"dp_max": p1b.STATS["dp_max"], "dev_max": fs["dev_max"], "status": fs["status"],
                            "ok": bool(fs["status"] == "DONE" and p1b.STATS["dp_max"] <= 1e-10 and fs["dev_max"] <= line)}
    with default_ka(), default_form("P1c"):
        y = y5_run(n=32, translate=True, uniform_mu=True)
    out["ii"] = {"momentum": y["momentum"], "status": y["status"], "ok": bool(y["status"] == "DONE" and y["momentum"] <= 1e-9)}
    d = []
    for k in (0, 1):
        with default_ka(), default_form("P1c"):
            a = y011_run(T / 64 / 2 ** k, n=32, nu=0.01, T=T, path="i")
        with default_ka(), default_form("P1cA"):
            b = y011_run(T / 64 / 2 ** k, n=32, nu=0.01, T=T, path="i")
        d.append(float(max(np.abs(a[0] - b[0]).max(), np.abs(a[1] - b[1]).max())))
    out["iii"] = {"diff": d, "ratio": d[0] / d[1] if d[1] else None, "ok": bool(d[1] and 3 <= d[0] / d[1] <= 5)}
    c = timetap._setup()
    with default_ka():
        a = timetap.tt2("KA", None, c, "P1c", expected=timetap.EXPECTED_P1B)
        b = timetap.tt3("KA", None, c, "P1c")
    out["timetap"] = {"tt2": a["pass"], "tt3": b["pass"], "ok": bool(a["pass"] and b["pass"])}
    out["ok"] = bool(all(v["ok"] for v in out.values() if isinstance(v, dict)))
    return out


def _a_job(a):
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.p1b import default_form
    from prototypes.mac_v3.stage1 import y5_run
    outdir, (form, r, dtn) = a
    p = os.path.join(outdir, "A_%s_r%g_dtn%g.json" % (form, r, dtn))
    if os.path.exists(p):
        return p
    with default_ka(), default_form("plain" if form == "KA" else form):
        y = y5_run(n=32, translate=True, dtn=dtn, ratio=r)
    json.dump({k: y.get(k) for k in ("status", "blew", "cfl_max", "momentum", "ke_increase_max", "seconds")},
              open(p, "w"), default=float)
    print("run=A %s r%g dtn%g %s %.0fs" % (form, r, dtn, y["status"], y["seconds"]), flush=True)
    return p


def stage_a(outdir):
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(outdir, (f, r, d)) for f in ("P1c", "P1b", "KA") for r in RATIOS_A for d in DTNS_A]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "8"))) as ex:
        list(ex.map(_a_job, jobs))
    S = {(f, r, d): json.load(open(os.path.join(outdir, "A_%s_r%g_dtn%g.json" % (f, r, d))))
         for f in ("P1c", "P1b", "KA") for r in RATIOS_A for d in DTNS_A}
    pairs = [(r, d) for r in RATIOS_A for d in DTNS_A if S[("KA", r, d)]["status"] == "DONE" and S[("P1b", r, d)]["status"] == "DONE"]
    bad = [(r, d) for (r, d) in pairs if S[("P1c", r, d)]["status"] != "DONE"]
    if len(pairs) < 4:
        w = "確かめられない（比べられる組が少ない）"
    elif bad:
        w = "P1c は高い密度比で不安定（崩れる組：%s）" % ", ".join("r%g dtN%g" % b for b in bad)
    else:
        w = "K-A・P1b より崩れない"
    return {"runs": {"%s|%g|%g" % k: v for k, v in S.items()}, "comparable_pairs": len(pairs), "word": w}


def main(argv):
    outdir, out = argv[0], argv[1]
    os.makedirs(outdir, exist_ok=True)
    res = {}
    sp = os.path.join(outdir, "stage0.json")
    if not os.path.exists(sp):
        json.dump(stage0(), open(sp, "w"), default=float)
    res["stage0"] = json.load(open(sp))
    print("stage=stage0 ok=%s" % res["stage0"]["ok"], flush=True)
    if not res["stage0"]["ok"]:
        res["word"] = "確かめられない（道具）"
        json.dump(res, open(out, "w"), ensure_ascii=False, default=float)
        print("stage=done", json.dumps({"word": res["word"]}, ensure_ascii=False), flush=True)
        return
    res["A"] = stage_a(outdir)
    print("stage=A", json.dumps({"word": res["A"]["word"]}, ensure_ascii=False), flush=True)
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float)
    if res["A"]["word"] != "K-A・P1b より崩れない":
        print("stage=done (stopped after A: to F)", flush=True)
        return
    print("stage=A_passed (stage B is run by the same fixed commit: v5c_run_b)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
