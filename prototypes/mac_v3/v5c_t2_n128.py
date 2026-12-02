"""#180 G2a (B 15:31 / F on #180: "T2 に N = 128 を 1 段足した正式の本"): T2 of P1c (time-aligned, the #499 script's
configuration) with N = 128 added, read on the grid pair N = 64 -> 128. Fixed and pushed BEFORE the run; run after C / E
OK and F's go (a formal run over the diagnosis cap, F).

Runs (P1c with K-A, Y5 moving, density ratio 1e3, uniform viscosity; dt = T / (148 2^k), k = 0..3, tol 1e-10; floors
  k = 3 at tol 1e-11 -- the #499 configuration exactly, v5c_t23_aligned._do's arguments):
  N = 128: 4 runs + 1 floor.
  N = 64: #499's records if they pass the gate (T0), otherwise 4 runs + 1 floor run again with the dossier (F allows
          it; in parallel with N = 128, about a quarter of its cost, the wall time unchanged). A rerun's fields are
          compared with #499's N = 64 records (the reproduction row T2).
Tool rows (read first; if any is not as stated, the reading stops: "道具を先に"):
  (T1) every run: status DONE, |end time - T| <= 1e-12, the T/4, T/2 samples aligned (steps % 4 == 0);
  (T0) #499's N = 64 records through the dossier gate (plan within a group, below): OK -> reused, else rerun;
  (T2) the reproduction (only if rerun): the rerun N = 64 fields equal #499's N = 64 fields, max |diff| <= 1e-12 x max |q| per run
       (the computation is deterministic; the dossier only records);
  (T4) each floor run through the gate with its group's k = 3 run: only the tolerance may differ (E's minor on #511);
  (T3) the dossier gate (prototypes.dossier.classify_gated) OK for each region: plan within a group = free dt, steps,
       relation dt * steps = T, required scheme S1V3 / P1c / KA; plan between the groups = free N, dt, steps with the same
       relation. Its INVALID / 確かめられない stops the reading of that region (word "確かめられない（門）").
Reading (fixed; #493 5.4's words and lines unchanged, the pair is N = 64 -> 128 instead of 32 -> 64). Two results,
  written apart (F その 36):
  (i)  the time order on a FIXED grid, per region and N: the grid word of 319_dt_coefficient.grid_word through the gate
       (QUADRATIC -> "時間 2 次", LINEAR -> "時間 1 次", NOISE -> "床より小さい", UNSETTLED -> "定まらない");
  (ii) how the dt coefficient depends on the grid, per region: the classify word through the gate ((0) / (a) hΔt /
       (b) Δt / (c) / 定まらない), its class: "(0)", "(a)", 残る ((b)・(c)), 床より小さい (both grids NOISE), 定まらない.
  The row's word (#493 5.4, as v5c_t23_aligned.read for T2, through v5b_run._regword).
  G2a's branch (B 15:31 as corrected by F その 36 before the run: (a) is NOT "成立"; exhaustive, in this order):
    (G-i)   any tool row not as stated, or any region 定まらない / 確かめられない（門） / 領域が小さい
            -> "読めない：道具（床・漸近）を先に"
    (G-ii0) every region (0) or 床より小さい, at least one (0)
            -> "(0)：時間 2 次の側（固定の格子でも Δt の 1 次が読めない大きさ）"
    (G-iia) every region (0), (a) or 床より小さい, at least one (a)
            -> "(a)：合成の 2 次の見込み。固定の格子では時間 1 次（G2 の行の成立とは書かない）"
    (G-iii) 軽い相の内部 残る, the other two (0), (a) or 床より小さい -> "軽い相だけ (b) の側：軽い相だけを対象に源の診断"
    (G-iv)  otherwise (重い相の内部 or 帯 残る, or every region 床より小さい) -> "B の分け方の外：F に上申（残る領域を併記）"
  Diagnostic (not a word; B's table form): per region, d_k = max |q_k - q_{k+1}| on the region (k = 0, 1, 2) for N = 64
  and 128, and the ratio d_k(64) / d_k(128) at the same dt (about 2: the dt coefficient ~ h, "hΔt"; about 1: "Δt").
  The floors (noise_floor per region and grid) are written to the record (C's minor on #499).
N = 64 (F その 36): #499's N = 64 records are put through the same gate first (tool row T0: the dossier gate with the
  plan below, the N = 128 runs' code and settings); if OK they are reused, otherwise N = 64 is run again with the
  dossier. Which one was done is written to the record ("n64": "reused" | "rerun") and to the PR.
Usage: python -m prototypes.mac_v3.v5c_t2_n128 <outdir> <out.json> <dir of #499's runs>
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

from prototypes.mac_v3 import v5b_run as R
from prototypes.mac_v3 import v5c_t23_aligned as A

NS = (64, 128)
TOL, TOL_FLOOR = 1e-10, 1e-11          # the runs' and the floor runs' tolerances (#511 as run; v5c_t2_floor sets others)
REGIONS = ("重い相の内部", "軽い相の内部", "帯")


def runs(ns=None):
    ns = NS if ns is None else ns
    return [("T2", "P1c", "-", n, k, TOL) for n in ns for k in range(4)] + [("T2", "P1c", "-", n, 3, TOL_FLOOR) for n in ns]


def _do(a):
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.p1b import default_form
    from prototypes.mac_v3.stage1 import y5_run
    import time
    outdir, r = a
    p = os.path.join(outdir, R._name(r))
    if os.path.exists(p + ".npz"):
        return p
    row, form, _, n, k, tol = r
    m0 = int(math.ceil(A.period(row) / A.DTREF))
    t0 = time.time()
    with default_ka(), default_form(form):
        rec = y5_run(n=n, translate=True, tol=tol, uniform_mu=True, keep_fields=True, n_steps=m0 * 2 ** k)
    f, u, v = rec["fields"] if "fields" in rec else (np.zeros((n, n)),) * 3
    np.savez(p + ".tmp.npz", f=f, u=u, v=v, status=rec["status"], t_end_error=rec.get("t_end_error", np.inf),
             steps=m0 * 2 ** k, time_record=json.dumps(rec.get("time_record")),
             dossier=json.dumps(rec.get("dossier"), default=float))
    os.replace(p + ".tmp.npz", p + ".npz")
    print("run=%s %s end_err %.1e %.0fs" % (R._name(r), rec["status"], rec.get("t_end_error", np.inf), time.time() - t0),
          flush=True)
    return p


def _load(d, r):
    p = os.path.join(d, R._name(r) + ".npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return {"f": z["f"], "q": np.concatenate([z["u"].ravel(), z["v"].ravel()]), "status": str(z["status"]),
            "t_end_error": float(z["t_end_error"]), "steps": int(z["steps"]),
            "time_record": json.loads(str(z["time_record"])) if "time_record" in z else None,
            "dossier": json.loads(str(z["dossier"])) if "dossier" in z else None}


def plans(T):
    from prototypes import dossier as DS
    m0 = int(math.ceil(T / A.DTREF))
    rel = [DS.product("dt", "steps", T)]
    col = DS.table(["steps"], [[m0 * 2 ** k] for k in range(4)], complete=True)   # F その 36: the dt column whole
    req = {"scheme.integrator": "S1V3", "scheme.form": "P1c", "scheme.carry": "KA"}
    return ({"free": ["dt", "steps"], "relations": rel + [col], "required": req},
            {"free": ["N", "dt", "steps"], "relations": rel, "required": req})


GRID = {"QUADRATIC": "時間 2 次", "LINEAR": "時間 1 次", "NOISE": "床より小さい", "UNSETTLED": "定まらない"}


def rclass(c):
    """The class of a region's classify result (through the gate): (0), (a), 残る, 床より小さい, 定まらない,
    確かめられない（門）."""
    w = c["word"]
    if w.startswith(("INVALID", "確かめられない")):
        return "確かめられない（門）"
    if w.startswith("(0)"):
        return "(0)"
    if w.startswith("(a)"):
        return "(a)"
    if w.startswith(("(b)", "(c)")):
        return "残る"
    if c.get("coarse") == "NOISE" and c.get("fine") == "NOISE":
        return "床より小さい"
    return "定まらない"


def branch(cls, tools_ok):
    """G2a's branch (B 15:31, corrected by F その 36), exhaustive in the order of the docstring."""
    v = [cls[k] for k in REGIONS]
    if not tools_ok or any(x in ("定まらない", "確かめられない（門）", "領域が小さい") for x in v):
        return "G-i", "読めない：道具（床・漸近）を先に"
    if all(x in ("(0)", "床より小さい") for x in v) and "(0)" in v:
        return "G-ii0", "(0)：時間 2 次の側（固定の格子でも Δt の 1 次が読めない大きさ）"
    if all(x in ("(0)", "(a)", "床より小さい") for x in v) and "(a)" in v:
        return "G-iia", "(a)：合成の 2 次の見込み。固定の格子では時間 1 次（G2 の行の成立とは書かない）"
    ok = ("(0)", "(a)", "床より小さい")
    if cls["軽い相の内部"] == "残る" and cls["重い相の内部"] in ok and cls["帯"] in ok:
        return "G-iii", "軽い相だけ (b) の側：軽い相だけを対象に源の診断"
    return "G-iv", "B の分け方の外：F に上申（残る領域：%s）" % "・".join(k for k in REGIONS if cls[k] == "残る")


def tg_of(S, T):
    return {"t_end": T, "t_measure": (S[NS[0]][0]["time_record"] or {}).get("t_measure_target", [])}


def floor_plan():
    """The floor run and its group's k = 3 run: only the tolerance differs (E's minor on #511)."""
    return {"free": ["tol"], "required": {"scheme.integrator": "S1V3", "scheme.form": "P1c", "scheme.carry": "KA"}}


def reuse_old_64(old, T):
    """T0: #499's N = 64 records through the dossier gate (plan within a group). Returns (ok, check)."""
    from prototypes import dossier as DS
    grp = [_load(old, ("T2", "P1c", "-", NS[0], k, 1e-10)) for k in range(4)]
    tr0 = (grp[0] or {}).get("time_record") or {}
    c = DS.check_dossier([g and g.get("dossier") for g in grp], {"t_end": T, "t_measure": tr0.get("t_measure_target", [])},
                         plans(T)[0])
    return c["status"] == "OK", c


def read(outdir, old, n64="rerun"):
    """n64: "rerun" (N = 64 run here, compared with old: T2), "reused" (N = 64 read from old), "fresh" (N = 64 run
    here, no comparison: T2 does not apply -- v5c_t2_floor, where old was run at another tolerance)."""
    from prototypes import dossier as DS
    dc = R._dc()
    T = A.period("T2")
    m0 = int(math.ceil(T / A.DTREF))
    dt0 = T / m0
    L = {r: _load(old if (n64 == "reused" and r[3] == NS[0]) else outdir, r) for r in runs()}
    res = {"missing": [R._name(r) for r, x in L.items() if x is None]}
    if res["missing"]:
        res["branch"] = ("G-i", "読めない：本が欠けている")
        return res
    t1 = {R._name(r): {"status": x["status"], "t_end_error": x["t_end_error"], "steps_mod4": x["steps"] % 4}
          for r, x in L.items()}
    t1_ok = all(v["status"] == "DONE" and v["t_end_error"] <= 1e-12 and v["steps_mod4"] == 0 for v in t1.values())
    rep = {}
    for r, x in (L.items() if n64 == "rerun" else ()):
        if r[3] == NS[0]:
            o = _load(old, r)
            rep[R._name(r)] = (None if o is None else float(np.abs(x["q"] - o["q"]).max()), float(np.abs(x["q"]).max()))
    t2_ok = all(d is not None and d <= 1e-12 * qm for d, qm in rep.values())
    res["n64"] = n64
    res["tool"] = {"T1": {"ok": t1_ok, "runs": t1},
                   "T2": {"ok": t2_ok, "max_abs_diff_vs_499": rep, "applies": n64 == "rerun"}}
    S = {n: [L[("T2", "P1c", "-", n, k, TOL)] for k in range(4)] for n in NS}
    Fl = {n: L[("T2", "P1c", "-", n, 3, TOL_FLOOR)] for n in NS}
    # E on #511 (minor): the floor run through the gate too -- the same as its group's k = 3 run but the tolerance
    fg = {n: DS.check_dossier([S[n][3]["dossier"], Fl[n]["dossier"]], tg_of(S, T), floor_plan()) for n in NS}
    res["tool"]["T4"] = {"ok": all(c["status"] == "OK" for c in fg.values()),
                         "floor_gate": {str(n): {"status": c["status"], "reasons": c["reasons"]} for n, c in fg.items()}}
    Rg = {n: R._regions(n, S[n][3]["f"]) for n in NS}
    tg = tg_of(S, T)
    plan, between = plans(T)
    regs = {}
    for reg in REGIONS:
        cnt = int(Rg[NS[0]][reg].sum())
        if cnt < 10:
            regs[reg] = {"rw": "領域が小さい", "faces_coarse": cnt}
            continue
        cf = [[x["q"][Rg[n][reg]] for x in S[n]] for n in NS]
        fl = [dc.noise_floor(cf[i][3], Fl[n]["q"][Rg[n][reg]]) for i, n in enumerate(NS)]
        c = DS.classify_gated(cf[0], cf[1], S[NS[0]][0]["time_record"]["dt"], [x["dossier"] for x in S[NS[0]]],
                              [x["dossier"] for x in S[NS[1]]], tg, plan, between, floors=fl, kind="max")
        gate = c.get("gate") or {}
        d = [[float(np.abs(cf[i][j] - cf[i][j + 1]).max()) for j in range(3)] for i in range(2)]
        rw = ("確かめられない（門）" if c["word"].startswith(("INVALID", "確かめられない")) else R._regword(c))
        gated = not c["word"].startswith(("INVALID", "確かめられない"))
        regs[reg] = {"i_time_order": {str(n): (GRID.get(c.get(g), "定まらない") if gated else "確かめられない（門）")
                                      for n, g in zip(NS, ("coarse", "fine"))},
                     "ii_class": rclass(c), "gate_axes": gate.get("axes"), "classify": c["word"], "gate": gate.get("status"), "gate_reasons": gate.get("reasons", []),
                     "s": c.get("s"), "a_fine": ((c.get("info") or ({}, {}))[1] or {}).get("a"), "faces_coarse": cnt,
                     "rw": rw, "differences": {str(NS[0]): d[0], str(NS[1]): d[1]},
                     "ratio_64_over_128": [d[0][j] / d[1][j] if d[1][j] > 0 else None for j in range(3)],
                     "floors": {str(NS[0]): fl[0], str(NS[1]): fl[1]}}
    rws = {k: v["rw"] for k, v in regs.items()}
    if any(v == "領域が小さい" for v in rws.values()):
        word = "確かめられない（領域が小さい）"
    elif any(v.startswith("確かめられない") for v in rws.values()):
        word = "確かめられない（門）"
    elif all(v == "無い" for v in rws.values()):
        word = "粘度一様の二相で、Δt 型が無い"
    elif any(v == "残る" for v in rws.values()):
        word = "Δt 型が残る（%s）" % "・".join(k for k, v in rws.items() if v == "残る")
    elif any(v == "定まらない" for v in rws.values()):
        word = "確かめられない（領域）"
    else:
        word = "判定できた領域は (0)・(a)、残りは時間の誤差が床より小さい（%s）" % "・".join(
            k for k, v in rws.items() if v == "床より小さい")
    res["T2"] = {"regions": regs, "word": word, "dt0": dt0}
    cls = {k: (v["ii_class"] if "ii_class" in v else v["rw"]) for k, v in regs.items()}
    res["branch"] = branch(cls, t1_ok and t2_ok and res["tool"]["T4"]["ok"])
    return res


def main(argv):
    from concurrent.futures import ProcessPoolExecutor
    outdir, out, old = argv[0], argv[1], argv[2]
    os.makedirs(outdir, exist_ok=True)
    jobs = sorted([(outdir, r) for r in runs()], key=lambda a: -(a[1][3] ** 2) * 2 ** a[1][4] / a[1][5] ** 0.01)
    ok64, t0 = reuse_old_64(old, A.period("T2"))
    n64 = "reused" if ok64 else "rerun"
    print("T0 #499 の N = %d：%s（門 %s：%s）" % (NS[0], n64, t0["status"], "；".join(t0["reasons"])[:300]), flush=True)
    jobs = [j for j in jobs if not (ok64 and j[1][3] == NS[0])]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "10"))) as ex:
        list(ex.map(_do, jobs))
    res = read(outdir, old, n64)
    res.setdefault("tool", {})["T0"] = {"n64": n64, "gate": t0}
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float)
    print("stage=done", json.dumps({"T2": (res.get("T2") or {}).get("word"), "branch": res.get("branch"),
                                    "tool_ok": {k: v.get("ok") for k, v in (res.get("tool") or {}).items()}},
                                   ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
