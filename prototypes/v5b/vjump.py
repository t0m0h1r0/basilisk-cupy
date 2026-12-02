"""#180 (G2; B, F 12-02 08:06): a DIAGNOSIS -- what makes the Delta-t type in the light phase's interior when the
viscosity jumps (D's 1-D model of PR #470, the form P1b). docs/operations.md 2.2 (4 sets, within the cap). Fixed and
pushed BEFORE the runs. Nothing here is a pass / fail; the fix, if any, is D's.

The model: D's design/checks/180_v5b_time_form.py at PR #470's commit 1ed8bb85 (loaded from a checkout given by --model;
setup, rate, transport, carried, regions, run, DC.classify used as they are). The same rules as D's (S3) / (L):
T = 0.25, mu_H = 2e-3, the initial value the physical eigenmode ("mode"), N = 128 and 256, four dt halving from dt0,
the regions (heavy interior, light interior, band), max norm, the word of 319_dt_coefficient.classify:
(0) 2nd order, (a) h dt type, (b) dt type, (c) the coefficient grows, otherwise "定まらない".

Sets (A's local choices are marked)
  1  density ratio 1, viscosity ratio 55, the interface NOT moving: no transport (C = 0 in setup: out = rate = 0; the
     configuration stays at a0, b0), the corrector's two SDIRK2 stages on the fixed viscosity (acc = 0); dt0 = T/128.
  2  the same, the interface moving at U = 1: D's run(..., "P1b", "mode") unchanged (= D's row L1).
  3  density ratio 1e3, viscosity ratios 1.5, 5, 55, P1b (D's 5.3 had 1, 2, 10, 55), dt0 = T/128.
  4  density ratio 1e3, viscosity ratio 55, P1b with the viscous term EXPLICIT (A's choice of scheme): the predictor and
     the rate-free half step u~ by forward Euler of m0^{-1} L0, the corrector by Heun on m2^{-1} L2 with the frozen
     transport rate acc: U1 = u + tau (acc + L2 u / m2), U = u + tau acc + tau/2 (L2 u + L2 U1) / m2. dt0 = T/2048
     (explicit stability: the light phase's m^{-1} L reaches ~0.15 / h^2; at N = 256, tau = 1.2e-4 < 2 / (0.15 * 256^2)).
Readings (per set; words fixed; a missing / non-finite run -> "確かめられない")
  1  heavy and light interiors both (0) or (a) -> "固定した粘度の場の、粘性の段（SDIRK2）そのものは Δt 型を作らない";
     either (b) -> "粘性の段そのものが Δt 型を作る"; otherwise -> "書かない".
  2  only with 1's first word: set 2 has (b) in the heavy or the light interior -> "界面が動くこと（粘度の場の動き、または
     輸送の運ぶ値：分けない）が要る"; otherwise "書かない".
  3  the light interior's a (N = 256) increases 1.5 < 5 < 55 -> "軽い相の Δt の係数は、粘度の跳びとともに増える"; otherwise
     "書かない". The types recorded.
  4  the light interior (0) or (a) -> "陰的な分け方（粘性の陰的な段）が、軽い相の Δt 型の源"; (b) -> "陰的な分け方ではない";
     otherwise "書かない".
Predictions (A's): 1 the first word (strong: SDIRK2 on a fixed linear system); 2 the word (as D's L1: heavy (b));
  3 the word (weak; D's 5.3 increased 2 -> 10 -> 55); 4 (b) -> "陰的な分け方ではない" (weak: D's 5.4 found the stage's
  viscosity time does not matter).
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np  # noqa: E402

T, MUH = 0.25, 2e-3
REG = ("重い相の内部", "軽い相の内部", "帯")
V = None


def _model(path):
    global V
    if V is None:
        spec = importlib.util.spec_from_file_location("v5b", os.path.join(path, "180_v5b_time_form.py"))
        V = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(V)
    return V


def step_fixed(u, n, tau, a, b, props):
    G = V.setup(n, 1.0, 0.0, a, b, *props)
    m = G["mm"]
    P2 = np.diag(m) - V.GAM * tau * G["L"]
    U1 = np.linalg.solve(P2, m * u)
    k1 = (U1 - u) / (V.GAM * tau)
    return np.linalg.solve(P2, m * (u + (1.0 - V.GAM) * tau * k1))


def step_explicit(u, n, ratio, C, a, b, props):
    h = 1.0 / n
    tau = C * h
    G0, G2 = V.setup(n, ratio, C, a, b, *props), V.setup(n, ratio, C, a + C * h, b + C * h, *props)
    m0, m2 = G0["mm"], G2["mm"]
    ut = u + 0.5 * tau * (G0["L"] @ u) / m0                 # the rate-free half step, explicit
    F = G0["out"] * V.carried(ut, G0, C, "KA")
    us = m0 * u / m2 - (F - np.roll(F, 1)) / m2            # P1b
    acc = (us - u) / tau
    L2u = (G2["L"] @ u) / m2
    U1 = u + tau * (acc + L2u)
    return u + tau * acc + 0.5 * tau * (L2u + (G2["L"] @ U1) / m2), m2


def job(arg):
    st, ratio, vr, n, k, model = arg
    _model(model)
    props = (MUH, MUH / vr)
    if st in (1, 2, 3):
        steps = 128 * 2 ** k
    else:
        steps = 2048 * 2 ** k
    C = T * n / steps
    if st in (2, 3):
        _, r = V.run((n, ratio, C, steps, props, "P1b", "mode"))
        return arg[:5], {"u": r["u"], "a": r["a"], "b": r["b"], "ok": r["ok"]}
    a, b = V.A0, V.B0
    md = V.mode(ratio, *props)
    u = V.HM.dual_average(lambda x: V.shape(x, a, md), n, ratio, a, b)
    ok = True
    for _ in range(steps):
        if st == 1:
            u = step_fixed(u, n, T / steps, a, b, props)
        else:
            u, _m = step_explicit(u, n, ratio, C, a, b, props)
            a, b = a + C / n, b + C / n
        if not np.isfinite(u).all():
            ok = False
            break
    return arg[:5], {"u": u, "a": a, "b": b, "ok": ok}


SETS = {1: [(1.0, 55.0)], 2: [(1.0, 55.0)], 3: [(1e3, 1.5), (1e3, 5.0), (1e3, 55.0)], 4: [(1e3, 55.0)]}


def words(res, st, ratio, vr):
    dt0 = T / (128 if st != 4 else 2048)
    fields = {n: [res[(st, ratio, vr, n, k)] for k in range(4)] for n in (128, 256)}
    if not all(f["ok"] for n in fields for f in fields[n]):
        return None
    out = {}
    for reg in REG:
        sel = {n: V.regions(n, fields[n][0]["a"], fields[n][0]["b"])[reg] for n in (128, 256)}
        cf = [[f["u"][sel[n]] for f in fields[n]] for n in (128, 256)]
        fl = [V.DC.noise_floor(c[3], c[3]) for c in cf]
        c = V.DC.classify(cf[0], cf[1], dt0, floors=fl, kind="max")
        out[reg] = {"word": c["word"], "s": c.get("s"), "a256": c["info"][1].get("a")}
    return out


def main(argv):
    from concurrent.futures import ProcessPoolExecutor
    model, outp = argv[0], argv[1]
    jobs = [(st, r, v, n, k, model) for st, rv in SETS.items() for r, v in rv for n in (128, 256) for k in range(4)]
    _model(model)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "8"))) as ex:
        res = dict(ex.map(job, jobs))
    W = {"%d|%g|%g" % (st, r, v): words(res, st, r, v) for st, rv in SETS.items() for r, v in rv}
    good = lambda w: w.startswith("(0)") or w.startswith("(a)")   # noqa: E731
    isb = lambda w: w.startswith("(b)")                            # noqa: E731
    R = {}
    w1 = W["1|1|55"]
    if w1 is None:
        R["1"] = "確かめられない"
    elif good(w1[REG[0]]["word"]) and good(w1[REG[1]]["word"]):
        R["1"] = "固定した粘度の場の、粘性の段（SDIRK2）そのものは Δt 型を作らない"
    elif isb(w1[REG[0]]["word"]) or isb(w1[REG[1]]["word"]):
        R["1"] = "粘性の段そのものが Δt 型を作る"
    else:
        R["1"] = "書かない"
    w2 = W["2|1|55"]
    R["2"] = ("確かめられない" if w2 is None else
              "界面が動くこと（粘度の場の動き、または輸送の運ぶ値：分けない）が要る"
              if R["1"].startswith("固定した") and (isb(w2[REG[0]]["word"]) or isb(w2[REG[1]]["word"])) else "書かない")
    w3 = [W["3|1000|%g" % v] for v in (1.5, 5.0, 55.0)]
    R["3"] = ("確かめられない" if any(x is None for x in w3) else
              "軽い相の Δt の係数は、粘度の跳びとともに増える"
              if w3[0][REG[1]]["a256"] < w3[1][REG[1]]["a256"] < w3[2][REG[1]]["a256"] else "書かない")
    w4 = W["4|1000|55"]
    R["4"] = ("確かめられない" if w4 is None else "陰的な分け方（粘性の陰的な段）が、軽い相の Δt 型の源"
              if good(w4[REG[1]]["word"]) else "陰的な分け方ではない" if isb(w4[REG[1]]["word"]) else "書かない")
    out = {"diagnosis": True, "model_commit": "1ed8bb85e3f39ef836eb00ac2eae45967feaf813", "table": W, "readings": R}
    with open(outp, "w") as fh:
        json.dump(out, fh, ensure_ascii=False, default=float)
    print("stage=done", json.dumps(R, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
