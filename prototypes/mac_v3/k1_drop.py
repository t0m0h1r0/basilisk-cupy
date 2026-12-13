"""G4 K-1 (#482 D 7669382425, E's reading spec 7669889179; the user's 118 / 119 on #145): does the static drop with the
COMPUTED (height-function) curvature relax to a discrete equilibrium, or does the flow persist? One run, the setting of
stage 1's Y4 (prototypes/mac_v3/stage1.drop_run, curvature "hf": TwoPhaseGridV3 periodic, N = 32, drop R = 0.2 at
(0.5, 0.5), density 1 / 1e-3, viscosity cases.r0_shear.MU, sigma = 1, the capillary dt), only the end time longer:
T_END = 3 tau_D = 48 (tau_D = rho D^2 / mu = 16, tau_r = rho R^2 / mu = 4; E 1). stage1.drop_run is called unchanged;
this module only widens its probe (FaceProbe) with E's quantities.

Method: the fixed-MAC / VOF prototype's static drop (CSF, height-function curvature). NOT CCD, NOT an operator derived
from CCD. A diagnosis of this one setting (N = 32, one version), not a pass / fail line and not a mathematical result.

Recorded (E 2): the max face speed every step and per window (WINDOWS); the kinetic energy (1/2 sum of the dual masses
times u^2) every step and per window; at t = 0 and every window's end: the interfacial cells' sigma kappa (mean,
standard deviation, max relative error against the exact 5 with the sign of t = 0's mean), the shape error (RMS over
the interfacial cells of h (f - f_circle) / R, f_circle = the fraction of the circle of the same area at the centroid),
the volume (sum f h^2, relative change), the centroid's drift / R, the total momentum, a_perp (gravity.residual_acceleration
of this time's f and its "hf" tension only: a column, not used by the cases); f_change_max (FaceProbe's max |f - f0|).
Interface length / surface energy: not measured (no tool in the prototype: "未計測"). E's revision (#482 7669968663, after D
7669899725): guard (ii) is f_change_max <= 0.05; the RMS shape error is recorded beside it.
Cases (E 3, fixed before the run; diagnostic lines, not the formal lines): see classify().
Usage: python -m prototypes.mac_v3.k1_drop --tools
       python -m prototypes.mac_v3.k1_drop <out.json> [--t-end T] [--dt-scale s]
       (K-1: T = 48, s = 1. K-3 (B #482 7672947532): the same setting with the time step halved, s = 1/2, and the end
       time E fixes before the run; T < 48 also for the reduced end-to-end check)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

from prototypes.mac_v3.stage1 import R_DROP, FaceProbe, drop_run

N = 32
T_END = 48.0
TAU_R, TAU_D = 4.0, 16.0
KAPPA_EXACT = 1.0 / R_DROP                       # 5
WINDOWS = ((0.5, 1.0), (4.0, 5.0), (9.0, 10.0), (19.0, 20.0), (29.0, 30.0), (47.0, 48.0))
LINES = {"relax": 1e-3, "persist": 0.1, "flat": (0.8, 1.25), "grow": 1.25, "volume": 1e-4, "f_change": 0.05,
         "drift": 0.01, "kstd": 0.5}
# tool row K1: stage 1's rerun record (docs/figures/mac_v3_stage1_rerun.json, runs/Y3s_drop_exact_seeded/U): the exact
# curvature's parasitic max over [0.5, 1] with eps = 0 (E 5 (1): "P = 8.75e-12")
Y3_RECORD = 8.747886435438978e-12
Y3_REL = 5e-3


def circle_fraction(n, cx, cy, r, refine=8):
    """The heavy fraction of the circle (cx, cy, r) on the prototype's cells (as y0.initial_fraction's drop)."""
    from basilisk_cupy import CartesianGrid
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.interface.fractions import fraction
    fun = lambda x, y: r - ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5             # noqa: E731
    return np.asarray(to_numpy(fraction(CartesianGrid((n, n)), fun, refine=refine)), float)


def centroid(f):
    """The heavy phase's centroid with f[i, j] at ((i + 1/2) h, (j + 1/2) h) (checked by tool row K0)."""
    n = f.shape[0]
    x = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    s = float(f.sum())
    return float((f * X).sum() / s), float((f * Y).sum() / s)


def shape_state(f, kappa):
    """At one time: volume, centroid, the shape error and the curvature statistics (interfacial cells)."""
    n = f.shape[0]
    h = 1.0 / n
    vol = float(f.sum()) * h * h
    cx, cy = centroid(f)
    req = math.sqrt(vol / math.pi)
    fc = circle_fraction(n, cx, cy, req)
    band = (f > 1e-6) & (f < 1 - 1e-6) | (fc > 1e-6) & (fc < 1 - 1e-6)
    shape = float(np.sqrt(np.mean((h * (f - fc)[band]) ** 2)) / R_DROP) if band.any() else 0.0
    k = kappa[np.isfinite(kappa)]
    return {"volume": vol, "centroid": [cx, cy], "drift_over_R": math.hypot(cx - 0.5, cy - 0.5) / R_DROP,
            "shape_error": shape, "kappa_mean": float(k.mean()) if k.size else None,
            "kappa_std": float(k.std()) if k.size else None, "kappa_cells": int(k.size), "kappa_values": k}


class K1Probe(FaceProbe):
    """FaceProbe + the kinetic energy, the momentum every step, and the shape / curvature state at t = 0 and at every
    window's end (the first step with t >= the end)."""

    def __init__(self, windows=WINDOWS):
        super().__init__(0.0, None)
        self.windows = windows
        self.ke, self.mom, self.states, self._next = [], [], {}, 0
        from prototypes.mac_v3.grid3 import Grid3
        from cases.r0_shear import RHO
        self.gf = Grid3(N, True, True, rho=RHO)

    def _state(self, f):
        from prototypes.mac_v3.gravity import residual_acceleration
        from prototypes.mac_v3.surface import cell_curvature, tension_force
        st = shape_state(f, cell_curvature(self.gf, f, 1.0))
        import warnings
        with warnings.catch_warnings(record=True) as ws:   # the diagnostic's own solver warnings: kept out of the
            warnings.simplefilter("always")                # run's count (drop_run counts the warnings of ITS solves)
            try:                                     # E 7669968663 2 (D 7669899725 4): a_perp of this time's f only; a column
                st["a_perp"] = residual_acceleration(self.gf, f, *tension_force(self.gf, f, 1.0, "hf"))
            except Exception as exc:                 # noqa: BLE001 -- recorded, not read by the cases
                st["a_perp"] = "取れない：%s" % type(exc).__name__
        st["a_perp_warnings"] = len(ws)
        return st

    def set_f0(self, f):
        super().set_f0(f)
        self.states["0"] = self._state(np.array(f, float))

    def step(self, t, u, v, mu_, mv, f):
        super().step(t, u, v, mu_, mv, f)
        self.ke.append(0.5 * float((mu_ * u * u).sum() + (mv * v * v).sum()))
        self.mom.append([float((mu_ * u).sum()), float((mv * v).sum())])
        while self._next < len(self.windows) and t >= self.windows[self._next][1] - 1e-12:
            self.states["%g" % self.windows[self._next][1]] = self._state(np.array(f, float))
            self._next += 1


def window_max(t, q, windows):
    t = np.asarray(t)
    out = []
    for a, b in windows:
        m = (t >= a - 1e-12) & (t <= b + 1e-12)
        out.append(float(np.max(np.asarray(q)[m])) if m.any() else None)
    return out


def guards(states, windows, speed_win, mass, vol0, f_change_max=None):
    """E 3's five guards (all needed for "緩和"), (ii) replaced by E's revision (#482): f_change_max <= 0.05 (the max
    over the run of |f(t) - f(0)|, FaceProbe's df), the RMS shape error only recorded beside it."""
    first, last = "%g" % windows[0][1], "%g" % windows[-1][1]
    s0, s1, sL = states["0"], states.get(first), states.get(last)
    if s1 is None or sL is None:
        return {"ok": False, "why": "窓の終わりの状態が無い"}
    L = LINES
    g = {"volume": max(abs(s["volume"] - vol0) / vol0 for s in states.values()) <= L["volume"],
         "f_change": f_change_max is not None and f_change_max <= L["f_change"],
         "drift": sL["drift_over_R"] <= L["drift"],
         "kappa_std": s0["kappa_std"] is not None and sL["kappa_std"] is not None and sL["kappa_std"] <= L["kstd"] * s0["kappa_std"],
         "momentum": sL.get("momentum_abs", 0.0) <= (speed_win[-1] or 0.0) * mass}
    return {"ok": all(g.values()), **g}


def classify(P, K, guard_ok):
    """E 3's cases from the windows' max speed P (P0 = the first, P_L = the last) and the windows' kinetic energy K."""
    if any(x is None for x in P) or len(P) < 2:
        return "決まらない"
    p0, pl, pl1 = P[0], P[-1], P[-2]
    L = LINES
    mono = all(P[k + 1] < P[k] for k in range(len(P) - 1)) and all(K[k + 1] < K[k] for k in range(len(K) - 1))
    if pl <= L["relax"] * p0 and mono:
        return "緩和" if guard_ok else "速度は小さくなったが、数値の散逸・形の変形・体積か運動量の誤差による見かけの改善の可能性"
    if pl > L["grow"] * pl1:
        return "増加"
    if pl >= L["persist"] * p0 and L["flat"][0] <= pl / pl1 <= L["flat"][1]:
        return "持続"
    return "決まらない"


def run(t_end=T_END, dt_scale=1.0):
    windows = tuple(w for w in WINDOWS if w[1] <= t_end + 1e-12) or ((0.5 * t_end, t_end),)
    pr = K1Probe(windows)
    rec, _ = drop_run(N, curvature="hf", t_end=t_end, probe=pr, dt_scale=dt_scale)   # K-3: dt_scale = 1/2
    q, t = pr.p.q, pr.p.t
    P = window_max(t, q.get("speed", []), windows)
    K = window_max(t, pr.ke, windows)
    from cases.r0_shear import RHO
    vol0 = pr.states["0"]["volume"]
    mass = RHO[0] * vol0 + RHO[1] * (1.0 - vol0)
    for key, s in pr.states.items():                          # the momentum at the state's time (the last step <= it)
        if key != "0" and pr.mom:
            i = max(0, int(np.searchsorted(np.asarray(t), float(key), side="right")) - 1)
            s["momentum_abs"] = math.hypot(*pr.mom[i])
        s.pop("kappa_values", None)
    s0 = pr.states["0"]
    sign = 1.0 if (s0["kappa_mean"] or 0) >= 0 else -1.0
    for s in pr.states.values():
        s["kappa_rel_err_vs_5"] = (abs((s["kappa_mean"] or 0) - sign * KAPPA_EXACT) / KAPPA_EXACT
                                   if s["kappa_mean"] is not None else None)
    gd = guards(pr.states, windows, P, mass, vol0, f_change_max=float(pr.p.df))
    word = classify(P, K, gd["ok"]) if rec["status"] == "DONE" else "決まらない（流しが %s）" % rec["status"]
    return {"run": {k: v for k, v in rec.items() if k != "transport_series"}, "windows": [list(w) for w in windows],
            "window_speed_max": P, "window_kinetic_max": K, "states": pr.states, "guards": gd, "case": word,
            "speed_series": {"t": t[::10], "speed": q.get("speed", [])[::10], "kinetic": pr.ke[::10]},
            "f_change_max": float(pr.p.df), "t_end": t_end, "dt_scale": dt_scale, "t_end_over": {"tau_r": t_end / TAU_R, "tau_D": t_end / TAU_D}}


# ---------------------------------------------------------------- tool rows
def tools():
    ok, info = {}, {}
    fc = circle_fraction(N, 0.31, 0.62, 0.15)                 # K0: the centroid's axes (f[i, j] at (x_i, y_j))
    c = centroid(fc)
    info["K0"] = c
    ok["K0"] = abs(c[0] - 0.31) <= 2e-3 and abs(c[1] - 0.62) <= 2e-3
    rec, _ = drop_run(N, curvature="exact", t_end=1.0)        # K1: stage 1's Y3 (eps = 0) reproduced
    info["K1"] = {"parasitic": rec.get("parasitic"), "record": Y3_RECORD}
    ok["K1"] = rec.get("parasitic") is not None and abs(rec["parasitic"] / Y3_RECORD - 1.0) <= Y3_REL
    w6 = list(range(6))                                       # K2: the cases on artificial histories
    cases = {"緩和": ([1.0 * 0.1 ** k for k in w6], [1.0 * 0.1 ** k for k in w6], True),
             "持続": ([1.0, 0.8, 0.6, 0.5, 0.5, 0.5], [1.0, 0.8, 0.6, 0.5, 0.5, 0.5], True),
             "増加": ([1.0, 0.8, 0.6, 0.5, 0.5, 0.7], [1, 1, 1, 1, 1, 1], True),
             "決まらない": ([1.0, 0.5, 0.2, 0.1, 0.05, 0.02], [1, 1, 1, 1, 1, 1], True)}
    got = {w: classify(P, K, g) for w, (P, K, g) in cases.items()}
    info["K2"] = got
    ok["K2"] = all(w == g for w, g in got.items()) and classify(cases["緩和"][0], cases["緩和"][1], False).startswith("速度は小さく")
    return ok, info


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--tools"]:
        ok, info = tools()
        print("TOOLS " + " ".join("%s=%s" % kv for kv in ok.items()), flush=True)
        print("TOOLS-INFO " + json.dumps(info, ensure_ascii=False, default=str), flush=True)
        return 0 if all(ok.values()) else 1
    out = argv[0]
    t_end = float(argv[argv.index("--t-end") + 1]) if "--t-end" in argv else T_END
    dt_scale = float(argv[argv.index("--dt-scale") + 1]) if "--dt-scale" in argv else 1.0   # K-3 (B #482 7672947532)
    if os.path.exists(out):
        print("stage=stopped (output exists)", flush=True)
        return 2
    t0 = time.time()
    ok, info = tools() if "--no-tools" not in argv else ({}, {})
    print("TOOLS " + " ".join("%s=%s" % kv for kv in ok.items()), flush=True)
    rec = {"tools": ok, "tools_info": info, "lines": LINES, "spec": "#482 E 7669889179・7669968663（D 7669382425 の K-1・7669899725）",
           "note": "固定 MAC・VOF の試作の静止液滴（CSF・高さ関数の曲率）。CCD ではなく、CCD から導いた作用素でもない。1 つの配置・N = 32・1 つの版での観測。"
                   "平衡に届かなかった事を、離散の平衡が無いという数学の結論にしない。界面の長さ・表面エネルギーは未計測"}
    if ok and not all(ok.values()):
        json.dump(rec, open(out, "w"), ensure_ascii=False, indent=1, default=float)
        print("stage=stopped (tools)", flush=True)
        return 1
    rec.update(run(t_end, dt_scale))
    rec["seconds"] = time.time() - t0
    json.dump(rec, open(out, "w"), ensure_ascii=False, indent=1, sort_keys=True, default=float)
    print("CASE %s" % rec["case"], flush=True)
    print("stage=done %.0fs" % rec["seconds"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
