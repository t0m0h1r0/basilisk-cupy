"""#444 (F's instruction): the cheap runs that separate the cause of stage 1's Y4 FAIL (the static drop with the
height-function curvature, N = 32, centre (0.5, 0.5), t = 1). NOT stage-1 runs; not counted in any verdict. The
predictions and the reading below are fixed and pushed BEFORE the runs.

Runs (stage1.drop_run, tol 1e-10, every step's margin_min / W_min recorded)
  (iv)  t = 0 only: the height-function sigma kappa (prototypes.mac_v3.surface.cell_curvature) in the interfacial
        cells against the exact 1 / R = 5: max |kappa_hf - 5| / 5, its distribution (quartiles), NaN / sign.
  base  Y4's U run again (the same configuration and code) with the per-step transport record (for the order).
  (iii) the curvature frozen at its t = 0 height-function values (the force still from the current f).
  (i)   density ratio 1 (rho = (1, 1)), the viscosities unchanged.
  (ii)  dt / 2.

Words of a run (in order)
  "破綻"     status STOPPED / UNCONVERGED / NONFINITE, or the parasitic's all-time max >= 1
  "有界"     status DONE, the parasitic's all-time max <= 0.1 and margin_min >= 0 (every step)
  "中間"     otherwise
Order (every run that is not 有界): t_m = the first step with margin_min < 0, t_p = the first step with parasitic > 0.1:
  "輸送の前提の破れが先" if t_m < t_p, "寄生流の増大が先" if t_p < t_m, "同じステップ" if equal, "片方だけ" otherwise.

Reading (one line per run; no combination beyond these)
  (iv)  max rel <= 0.05, no NaN in the interfacial cells, all positive -> "曲率の値は、高さ関数の通常の精度の内（値の誤りの
        印は無い）"; max rel > 0.2, or a NaN / negative value in an interfacial cell -> "曲率の値の誤りの疑い"; else
        "どちらとも言えない".
  (iii) 有界 -> "曲率の時間の変化（f → 曲率の帰還）が引き金"; 破綻 -> "初めの曲率の誤差だけで破綻する（時間の変化は要らない）";
        中間 -> "どちらとも言えない".
  (i)   有界 -> "密度の跳びが要る"; 破綻 -> "密度の跳びは要らない"; 中間 -> "どちらとも言えない".
  (ii)  有界 -> "時間刻みの安定の側（Δt を小さくすると止まる）"; 破綻 -> "Δt を 1/2 にしても破綻する"; 中間 -> "どちらとも言えない".
  base  破綻 (as stage 1) -> "段 1 の本を再現"; otherwise -> "段 1 の本と違う（決定論のはず：実装・環境を調べる）".

CHANGES AFTER THE FIRST RUNS (C / E's reviews of 141a1c2 and F's table on #444, written after A had seen each run's
one-line word in the log of the first run; the first run's record is kept apart, not used):
  (1) E's major 1: "破綻" only for STOPPED, NONFINITE, an exception of a solve (``blew`` set) or the parasitic >= 1; a
      run UNCONVERGED by warnings only (no exception) reads "中間" ("どちらとも言えない"), its warning count recorded.
  (2) C's important 1: (iii) records, every step, the faces with a fraction jump > 1e-3 and no curvature on either
      side; any such face before the breakdown (or anywhere, for a run that does not break down) -> (iii) reads
      "どちらとも言えない（曲率の無い面ができた）".
  (3) E's minor: every step's f_min, f_max recorded. (i)'s reading when 有界 adds "（Δt は密度比 1000 の毛管の上限の
      まま：上限に対する比も下がる）".
  (4) F: (iv) also gives the current library's height-function curvature on the current solver's own initial fraction of
      the same configuration (cases.r0_combined_tension.static_drop: fraction of R^2 - r^2, refine 8, periodic).

Predictions (A's, weak; fixed before the runs)
  (iv)  "通常の精度の内": A has SEEN these values in a smoke test before stage 1 (sigma kappa 5.048-5.116 in the
        interfacial cells, N = 32: max rel 2.3 %), so this is not a blind prediction.
  base  破綻 (deterministic).  (iii) 破綻.  (i) 有界.  (ii) 破綻.  No prediction of the order.
"""

from __future__ import annotations

import json
import sys

import numpy as np

RUNS = {"base": dict(curvature="hf"), "iii_frozen": dict(curvature="frozen"),
        "i_rho1": dict(curvature="hf", rho=(1.0, 1.0)), "ii_dt_half": dict(curvature="hf", dt_scale=0.5)}
READ = {"iii_frozen": {"有界": "曲率の時間の変化（f → 曲率の帰還）が引き金",
                       "破綻": "初めの曲率の誤差だけで破綻する（時間の変化は要らない）"},
        "i_rho1": {"有界": "密度の跳びが要る", "破綻": "密度の跳びは要らない"},
        "ii_dt_half": {"有界": "時間刻みの安定の側（Δt を小さくすると止まる）", "破綻": "Δt を 1/2 にしても破綻する"},
        "base": {"破綻": "段 1 の本を再現"}}


def current_library_curvature(n=32, R=0.2):
    """F (#444): the current library's height-function sigma kappa on the current solver's own initial fraction of
    R7's configuration (cases.r0_combined_tension.static_drop), the same function the current solver calls
    (basilisk_cupy.interface.curvature.curvature with the field's periodic boundary conditions)."""
    from basilisk_cupy import BoundaryConditions, CartesianGrid
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.interface.curvature import curvature
    from basilisk_cupy.interface.fractions import fraction
    from basilisk_cupy.interface.heights import NODATA
    grid = CartesianGrid((n, n))
    f0 = np.asarray(to_numpy(fraction(grid, lambda x, y: R * R - (x - 0.5) ** 2 - (y - 0.5) ** 2, refine=8)), float)
    k = np.asarray(to_numpy(curvature(f0, BoundaryConditions.periodic(2), grid, sigma=1.0)), float)
    k = np.where(k == NODATA, np.nan, k)
    return f0, k


def _stats(f, k):
    mixed = (f > 1e-12) & (f < 1 - 1e-12)
    vals = k[mixed]
    nan = int(np.isnan(vals).sum())
    fin = vals[np.isfinite(vals)]
    rel = np.abs(fin - 5.0) / 5.0
    return {"cells": int(mixed.sum()), "nan": nan, "quartiles": np.percentile(fin, [0, 25, 50, 75, 100]).tolist(),
            "max_rel": float(rel.max()), "mean": float(fin.mean()), "negative": int((fin <= 0).sum())}


def curvature_check(n=32):
    from cases.r0_shear import RHO
    from prototypes.mac_v3.grid3 import Grid3
    from prototypes.mac_v3.surface import cell_curvature
    from prototypes.mac_v3.y0 import initial_fraction
    gf = Grid3(n, True, True, rho=RHO)
    f = initial_fraction(n, "drop")
    k = cell_curvature(gf, f, 1.0)
    mixed = (f > 1e-12) & (f < 1 - 1e-12)
    vals = k[mixed]
    nan = int(np.isnan(vals).sum())
    fin = vals[np.isfinite(vals)]
    rel = np.abs(fin - 5.0) / 5.0
    q = np.percentile(fin, [0, 25, 50, 75, 100]).tolist() if fin.size else []
    mx = float(rel.max()) if fin.size else float("nan")
    if mx <= 0.05 and nan == 0 and (fin > 0).all():
        word = "曲率の値は、高さ関数の通常の精度の内（値の誤りの印は無い）"
    elif mx > 0.2 or nan > 0 or (fin <= 0).any():
        word = "曲率の値の誤りの疑い"
    else:
        word = "どちらとも言えない"
    f1, k1 = current_library_curvature(n)
    return {"cells": int(mixed.sum()), "nan": nan, "quartiles": q, "max_rel": mx, "mean": float(fin.mean()),
            "word": word, "current_library": _stats(f1, k1),
            "fraction_difference_max": float(np.abs(f1 - f).max())}


def run_word(r):
    par = r.get("parasitic_all")
    if r["status"] in ("STOPPED", "NONFINITE") or (r["status"] == "UNCONVERGED" and r.get("blew")) \
            or (par is not None and par >= 1.0):
        return "破綻"
    tr = r.get("transport_series") or []
    if r["status"] == "DONE" and par is not None and par <= 0.1 and all(x[1] >= 0 for x in tr):
        return "有界"
    return "中間"


def order(r):
    tr = r.get("transport_series") or []
    tm = next((x[0] for x in tr if x[1] < 0), None)
    t_ = r["probe"]["series_t"]
    p = r["probe"]["series"]["parasitic"]
    tp = next((t for t, x in zip(t_, p) if x > 0.1), None)
    if tm is None or tp is None:
        w = "片方だけ" if (tm is not None or tp is not None) else "どちらも無い"
    else:
        w = "輸送の前提の破れが先" if tm < tp else "寄生流の増大が先" if tp < tm else "同じステップ"
    return {"t_margin_negative": tm, "t_parasitic_0.1": tp, "word": w,
            "note": "the parasitic series is thinned to <= 400 points (Probe.summary); t_p is within one stride"}


def one(name):
    from prototypes.mac_v3.stage1 import drop_run
    r, _ = drop_run(n=32, **RUNS[name])
    w = run_word(r)
    r["diag_word"] = w
    r["reading"] = READ[name].get(w, "段 1 の本と違う（決定論のはず：実装・環境を調べる）" if name == "base" else "どちらとも言えない")
    tr = r.get("transport_series") or []
    r["warnings_unconverged"] = (r.get("solves") or {}).get("pressure", {}).get("unconverged")
    if name == "iii_frozen":                               # C's important 1
        stop = len(tr) if w != "破綻" else len(tr)       # the series ends at the breakdown when the run stopped
        t_par1 = next((t for t, x in zip(r["probe"]["series_t"], r["probe"]["series"]["parasitic"]) if x >= 1.0), None)
        cut = [x for x in tr[:stop] if t_par1 is None or x[0] <= t_par1]
        nf = [x[0] for x in cut if x[5] > 0]
        r["faces_without_curvature_first_t"] = nf[0] if nf else None
        if nf:
            r["reading"] = "どちらとも言えない（曲率の無い面ができた）"
    if name == "i_rho1" and w == "有界":
        r["reading"] += "（Δt は密度比 1000 の毛管の上限のまま：上限に対する比も下がる）"
    if tr:
        r["f_min_all"], r["f_max_all"] = float(min(x[3] for x in tr)), float(max(x[4] for x in tr))
    r["order"] = order(r) if w != "有界" else None
    return r


def main(out):
    from concurrent.futures import ProcessPoolExecutor
    res = {"iv": curvature_check()}
    print("run=iv word=%s" % res["iv"]["word"], flush=True)
    with ProcessPoolExecutor(4) as ex:
        for name, r in zip(RUNS, ex.map(one, list(RUNS))):
            res[name] = r
            print("run=%s status=%s word=%s reading=%s" % (name, r["status"], r["diag_word"], r["reading"]), flush=True)
    with open(out, "w") as fh:
        json.dump(res, fh, ensure_ascii=False, default=float)
    print("stage=done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
