"""#319 (the user's decision 19, item 3; F): separating stage 1's Y4 parasitic current (the static drop with the
height-function curvature, N = 32, centre (0.5, 0.5), t = 1; the version with the design's force timing, PR #447).
Up to 4 new runs; the reading table fixed and pushed BEFORE the runs. A diagnosis: R7's comparison with the current
solver stays "未確認" (stage 2); nothing here says the force-timing fix secured the physical accuracy.

Quantity: P = the parasitic current's all-time max (stage1's definition); recorded too: its max over t in [0.5, 1],
the drift's all-time max, margin_min, f_min / f_max.
Runs (stage1.drop_run, curvature "hf" unless said)
  R-0  the base: Y4's U run again (the same code as docs/figures/mac_v3_stage1_rerun.json's Y4_drop_hf_U)
       -> must equal that record (except the time fields); otherwise the other readings are "確かめられない"
  R-a  the exact curvature: NOT run -- stage 1's Y3 (the same placement with kappa = 1/R; the seeded compound's U run)
  R-b  the interface not moving: advect = False (no predictor advection, no transport: f stays f^0)
  R-c  dt / 2
  R-d  density ratio 1 (rho = (1, 1); the viscosities unchanged; dt as R-0: the capillary limit of ratio 1000)
Readings (x = P(run) / P(R-0); one line per run; no combination). E's important 1 on aa4f1c4: a run whose status is not
DONE reads "確かめられない（本が <status>）"; R-0 not DONE makes every reading "確かめられない".
  R-a  (C's minor: Y3's U run must have the same n, dt, steps, tolerance as R-0, else "確かめられない")
       x <= 1e-3 -> "曲率の誤差が要る（厳密な曲率では、寄生流は求解の水準）"; otherwise "曲率の誤差だけでは説明できない"
  R-b  (C's important 1: advect=False cuts BOTH the fraction's transport and the momentum advection; not separated;
       E's minor: f fixed also removes the old / new difference of the force's phi-bar)
       x >= 0.5 -> "移流（体積率の輸送と運動量の移流）は要らない：静止した体積率と曲率の誤差だけで出る";
       x <= 0.1 -> "移流（体積率の輸送か運動量の移流の、どちらか、または両方）が要る：分けない"; otherwise "どちらとも言えない"
  R-c  0.7 <= x <= 1.4 -> "時間積分（Δt）に依らない"; x <= 0.6 -> "時間積分の誤差が主"; otherwise "どちらとも言えない"
  R-d  (C's minor: the inertia of the light phase changes too) x <= 0.1 -> "密度比 1000 が要る（密度の跳びの離散化か、
       軽い相の慣性の小ささ：分けない）"; x >= 0.5 -> "密度比に依らない"; otherwise "どちらとも言えない"
Predictions (A's, weak): R-0 equal; R-a 曲率の誤差が要る (Y3's 8.7e-12 already seen); R-b 界面の動きは要らない;
R-c 時間積分に依らない; R-d no prediction.
"""

from __future__ import annotations

import json
import os
import sys

RUNS = {"R-0": {}, "R-b": {"advect": False}, "R-c": {"dt_scale": 0.5}, "R-d": {"rho": (1.0, 1.0)}}


def _job(a):
    from prototypes.mac_v3.stage1 import drop_run
    name, kw = a
    r, _ = drop_run(n=32, curvature="hf", **kw)
    print("run=%s status=%s" % (name, r["status"]), flush=True)
    return name, json.loads(json.dumps(r, default=float))


def _strip(x, drop=("seconds", "wall_seconds", "step_seconds_mean", "poisson_seconds", "inner_seconds")):
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in drop}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


def main(out):
    from concurrent.futures import ProcessPoolExecutor
    with open("docs/figures/mac_v3_stage1_rerun.json") as fh:
        rec = json.load(fh)
    base_rec = rec["runs"]["Y4_drop_hf_U"]
    y3 = rec["runs"]["Y3s_drop_exact_seeded"]["U"]
    with ProcessPoolExecutor(4) as ex:
        runs = dict(ex.map(_job, list(RUNS.items())))
    r0 = runs["R-0"]
    # the comparison of whole records (A's error in the first run: comparing key by key skipped _strip's drop of the
    # top-level "seconds"; the only differing field was the run's time -- see #319)
    keys = (set(r0) & set(base_rec)) - {"key", "kwargs"}
    same = _strip({k: r0[k] for k in keys}) == _strip({k: base_rec[k] for k in keys})
    P0 = r0.get("parasitic_all")
    res = {"diagnosis": True, "R-0": {"equal_to_record": bool(same), "P": P0}}

    def row(name, P, words, status="DONE"):
        if status != "DONE":                                  # E's important 1: a run that did not end normally
            return {"P": P, "x": None, "word": "確かめられない（本が %s）" % status}
        if not same or P is None or P0 in (None, 0):
            return {"P": P, "x": None, "word": "確かめられない"}
        x = P / P0
        return {"P": P, "x": x, "word": words(x)}
    same_cfg = all(y3.get(k) == r0.get(k) for k in ("n", "dt", "steps", "tolerance", "steps_planned"))
    if r0.get("status") != "DONE":
        same = False                                          # the base did not end normally: nothing is read
    res["R-a"] = (row("R-a", y3.get("parasitic_all"),
                      lambda x: "曲率の誤差が要る（厳密な曲率では、寄生流は求解の水準）" if x <= 1e-3 else
                      "曲率の誤差だけでは説明できない", y3.get("status")) if same_cfg else
                  {"P": y3.get("parasitic_all"), "x": None, "word": "確かめられない（Y3 の本の設定が R-0 と違う）"})
    res["R-a"]["config"] = {k: (y3.get(k), r0.get(k)) for k in ("n", "dt", "steps", "tolerance", "steps_planned")}
    res["R-b"] = row("R-b", runs["R-b"].get("parasitic_all"),
                     lambda x: ("移流（体積率の輸送と運動量の移流）は要らない：静止した体積率と曲率の誤差だけで出る（体積率が動かないので、力の φ̄ の新旧の差も無い）" if x >= 0.5 else
                                "移流（体積率の輸送か運動量の移流の、どちらか、または両方）、または力の φ̄ の新旧の差が要る：分けない（体積率を止めると 3 つとも消える）" if x <= 0.1 else
                                "どちらとも言えない"), runs["R-b"].get("status"))
    res["R-c"] = row("R-c", runs["R-c"].get("parasitic_all"),
                     lambda x: ("時間積分（Δt）に依らない" if 0.7 <= x <= 1.4 else "時間積分の誤差が主" if x <= 0.6 else
                                "どちらとも言えない"), runs["R-c"].get("status"))
    res["R-d"] = row("R-d", runs["R-d"].get("parasitic_all"),
                     lambda x: ("密度比 1000 が要る（密度の跳びの離散化か、軽い相の慣性の小ささ：分けない）" if x <= 0.1 else
                                "密度比に依らない" if x >= 0.5 else "どちらとも言えない"), runs["R-d"].get("status"))
    for name, r in runs.items():
        res.setdefault(name, {}).update({k: r.get(k) for k in ("status", "parasitic", "parasitic_all", "drift_all",
                                                               "margin_min", "W_min", "dt", "steps")})
    with open(out, "w") as fh:
        json.dump(res, fh, ensure_ascii=False)
    print("stage=done", json.dumps({k: res[k].get("word") for k in ("R-a", "R-b", "R-c", "R-d")}, ensure_ascii=False),
          flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
