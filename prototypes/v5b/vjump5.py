"""#180 G2b (D's formula on #180 08:38, F 08:39): 3 runs -- is the smooth-viscosity set's dt type (vjump3's set 3, width
1/64, coefficient 10.4) D's term (theta - 1/2) tau^2 [B, A] w, the corrector's viscosity configuration time? D's 1-D model
(PR #470, 1ed8bb8), density ratio 1e3, viscosity ratio 55, U = 1, T = 0.25, dt0 = T/128, N = 128, 256; the smooth mu of
vjump3 (w = 1/64). Fixed and pushed BEFORE the run. A diagnosis.
Forms: the corrector's two SDIRK2 stages with the viscous matrix of the configuration at t_n + theta tau:
  new (theta = 1, as now), mid (theta = 1/2), old (theta = 0). u~_b's matrix stays at the old configuration (as now).
Quantity: the dt coefficient FIELD a1 (319_dt_coefficient.grid_word, N = 256, the light interior).
Words (NOISE separate: a form's light interior NOISE on both grids -> that comparison "床より小さい（判定しない）")
  mid:  |a1_mid| / |a1_new| <= 0.3 -> "中点で大きく減る"; >= 0.7 -> "中点で減らない"; otherwise "どちらとも言えない".
  old:  rho = <a1_old, a1_new> / |a1_new|^2 in [-1.4, -0.7] -> "古い配置で符号が逆"; in [0.7, 1.4] -> "古い配置でも同じ";
        otherwise "どちらとも言えない".
  both D's ("大きく減る" and "符号が逆") -> "式の項と合う"; both "減らない" and "同じ" -> "変わらない（別の源）";
  otherwise "どちらとも言えない".
Prediction (D's, fixed on #180 08:38 as "この式の項なら"): mid 大きく減る, old 符号が逆 -- D gives it as the test, not as a
  claim that the smooth set IS the term. A's: no prediction.
"""

from __future__ import annotations

import json
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np  # noqa: E402

from prototypes.v5b import vjump as J  # noqa: E402
from prototypes.v5b import vjump3 as K  # noqa: E402

T = 0.25
THETA = {"new": 1.0, "mid": 0.5, "old": 0.0}


def step(u, n, C, a, b, props, theta):
    V = J.V
    h = 1.0 / n
    tau = C * h
    G0, G2 = V.setup(n, K.RATIO, C, a, b, *props), V.setup(n, K.RATIO, C, a + C * h, b + C * h, *props)
    L0 = K._smooth_L(n, a, b, props)
    Lc = K._smooth_L(n, a + theta * C * h, b + theta * C * h, props)
    m0, m2 = G0["mm"], G2["mm"]
    ut = np.linalg.solve(np.diag(m0) - 0.5 * tau * L0, m0 * u)
    F = G0["out"] * V.carried(ut, G0, C, "KA")
    us = m0 * u / m2 - (F - np.roll(F, 1)) / m2
    acc = (us - u) / tau
    P2 = np.diag(m2) - V.GAM * tau * Lc
    U1 = np.linalg.solve(P2, m2 * (u + V.GAM * tau * acc))
    k1 = (U1 - u) / (V.GAM * tau)
    return np.linalg.solve(P2, m2 * (u + (1.0 - V.GAM) * tau * k1 + V.GAM * tau * acc))


def job(arg):
    form, n, k, model = arg
    J._model(model)
    V = J.V
    props = (K.MUH, K.MUH / K.VR)
    steps = 128 * 2 ** k
    C = T * n / steps
    a, b = V.A0, V.B0
    md = V.mode(K.RATIO, *props)
    u = V.HM.dual_average(lambda x: V.shape(x, a, md), n, K.RATIO, a, b)
    ok = True
    for _ in range(steps):
        u = step(u, n, C, a, b, props, THETA[form])
        a, b = a + C / n, b + C / n
        if not np.isfinite(u).all():
            ok = False
            break
    return arg[:3], {"u": u, "a": a, "b": b, "ok": ok}


def main(argv):
    from concurrent.futures import ProcessPoolExecutor
    model, outp = argv[0], argv[1]
    J._model(model)
    V = J.V
    jobs = [(f, n, k, model) for f in THETA for n in (128, 256) for k in range(4)]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "8"))) as ex:
        res = dict(ex.map(job, jobs))
    out = {"diagnosis": True, "model_commit": "1ed8bb85e3f39ef836eb00ac2eae45967feaf813"}
    if not all(r["ok"] for r in res.values()):
        out["word"] = "確かめられない（本が有限でない）"
    else:
        A1, types, noise = {}, {}, {}
        for f in THETA:
            fields = {n: [res[(f, n, k)] for k in range(4)] for n in (128, 256)}
            types[f] = {}
            for reg in J.REG:
                sel = {n: V.regions(n, fields[n][0]["a"], fields[n][0]["b"])[reg] for n in (128, 256)}
                cf = [[x["u"][sel[n]] for x in fields[n]] for n in (128, 256)]
                fl = [V.DC.noise_floor(x[3], x[3]) for x in cf]
                cl = V.DC.classify(cf[0], cf[1], T / 128, floors=fl, kind="max")
                types[f][reg] = {"word": cl["word"], "s": cl.get("s"), "a256": cl["info"][1].get("a")}
                if reg == "軽い相の内部":
                    noise[f] = cl.get("coarse") == "NOISE" and cl.get("fine") == "NOISE"
                    A1[f] = np.asarray(V.DC.grid_word(cf[1], T / 128, fl[1], None, "max")[1], float)
        rmid = float(np.linalg.norm(A1["mid"]) / np.linalg.norm(A1["new"]))
        rho = float(A1["old"] @ A1["new"] / (A1["new"] @ A1["new"]))
        wm = ("床より小さい（判定しない）" if noise["mid"] or noise["new"] else
              "中点で大きく減る" if rmid <= 0.3 else "中点で減らない" if rmid >= 0.7 else "どちらとも言えない")
        wo = ("床より小さい（判定しない）" if noise["old"] or noise["new"] else
              "古い配置で符号が逆" if -1.4 <= rho <= -0.7 else "古い配置でも同じ" if 0.7 <= rho <= 1.4 else "どちらとも言えない")
        wall = ("式の項と合う" if wm == "中点で大きく減る" and wo == "古い配置で符号が逆" else
                "変わらない（別の源）" if wm == "中点で減らない" and wo == "古い配置でも同じ" else "どちらとも言えない")
        out.update(types=types, mid_ratio=rmid, old_rho=rho, mid_word=wm, old_word=wo, word=wall)
    with open(outp, "w") as fh:
        json.dump(out, fh, ensure_ascii=False, default=float)
    print("stage=done", json.dumps({k: out.get(k) for k in ("word", "mid_word", "old_word", "mid_ratio", "old_rho")},
                                   ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
