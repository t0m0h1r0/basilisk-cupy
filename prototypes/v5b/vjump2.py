"""#180 (G2; F 12-02 on #180): a NEW diagnosis (vjump.py's sets 1, 2 are NOT re-read): sets 1, 2 run again with the
reading table that has the NOISE row, plus the path sets (which time's interface makes the viscosity). D's 1-D model of
PR #470 at 1ed8bb8 (as vjump.py). Fixed and pushed BEFORE the run.

Where the viscosity field enters P1b in D's model (A's reading of 180_v5b_time_form.s1_step, recorded): the rate-free half
step u~_b solves (m0 - tau/2 L0) u~ = m0 u with L0 at the OLD interface; the corrector's two stages use L2 at the NEW
interface; the predictor's solution Uh is not used by P1b (nor by KA). F's three places are mapped to:
  Pa  u~_b's viscous matrix at the NEW interface (L2), everything else as P1b;
  Pb  u~_b's viscous matrix at the MID interface (a + C h / 2);
  Pc  the corrector's matrix at the OLD interface (L0) -- the reverse swap, a control.
Sets: S1 density 1, viscosity ratio 55, the interface fixed (vjump's set 1); S2 the same, moving (= D's L1);
      Pa, Pb, Pc at density 1e3, viscosity ratio 55 (the G2 case; dt0 = T/128, N = 128, 256 as D's (S3)).
Word per region (fixed): (0), (a) or NOISE ("the time difference below 30 x the floor") -> "無い"; (b) or (c) -> "残る";
      otherwise "定まらない".
Readings
  S1  heavy and light interiors both "無い" -> "固定した粘度の場の粘性の段（SDIRK2）そのものは Δt 型を作らない";
      either "残る" -> "粘性の段そのものが Δt 型を作る"; otherwise "書かない".
  S2  only with S1's first word: S2's heavy or light interior "残る" -> "界面が動くこと（粘度の場の動き、または輸送の運ぶ
      値：分けない）が要る"; otherwise "書かない".
  Pa, Pb, Pc  the light interior "無い" -> "この時刻の替えで、軽い相の Δt 型が消える"; "残る" -> "消えない"; otherwise "書かない".
Predictions (A's): S1 the first word (strong); S2 the word (medium: vjump's values); Pa, Pb, Pc "消えない" (weak:
  D's 5.4 found the corrector's viscosity time does not matter; for u~_b no basis).
"""

from __future__ import annotations

import json
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np  # noqa: E402

from prototypes.v5b import vjump as J  # noqa: E402

T, MUH, REG = J.T, J.MUH, J.REG


def step_path(u, n, ratio, C, a, b, props, path):
    V = J.V
    h = 1.0 / n
    tau = C * h
    G0, G2 = V.setup(n, ratio, C, a, b, *props), V.setup(n, ratio, C, a + C * h, b + C * h, *props)
    Gm = V.setup(n, ratio, C, a + 0.5 * C * h, b + 0.5 * C * h, *props)
    m0, m2 = G0["mm"], G2["mm"]
    Lub = {"Pa": G2["L"], "Pb": Gm["L"]}.get(path, G0["L"])
    ut = np.linalg.solve(np.diag(m0) - 0.5 * tau * Lub, m0 * u)
    F = G0["out"] * V.carried(ut, G0, C, "KA")
    us = m0 * u / m2 - (F - np.roll(F, 1)) / m2
    acc = (us - u) / tau
    Lc = G0["L"] if path == "Pc" else G2["L"]
    P2 = np.diag(m2) - V.GAM * tau * Lc
    U1 = np.linalg.solve(P2, m2 * (u + V.GAM * tau * acc))
    k1 = (U1 - u) / (V.GAM * tau)
    return np.linalg.solve(P2, m2 * (u + (1.0 - V.GAM) * tau * k1 + V.GAM * tau * acc))


def job(arg):
    st, ratio, vr, n, k, model = arg
    J._model(model)
    V = J.V
    if st in ("S1", "S2"):
        _, r = J.job((1 if st == "S1" else 2, ratio, vr, n, k, model))
        return arg[:5], r
    props = (MUH, MUH / vr)
    steps = 128 * 2 ** k
    C = T * n / steps
    a, b = V.A0, V.B0
    md = V.mode(ratio, *props)
    u = V.HM.dual_average(lambda x: V.shape(x, a, md), n, ratio, a, b)
    ok = True
    for _ in range(steps):
        u = step_path(u, n, ratio, C, a, b, props, st)
        a, b = a + C / n, b + C / n
        if not np.isfinite(u).all():
            ok = False
            break
    return arg[:5], {"u": u, "a": a, "b": b, "ok": ok}


SETS = {"S1": (1.0, 55.0), "S2": (1.0, 55.0), "Pa": (1e3, 55.0), "Pb": (1e3, 55.0), "Pc": (1e3, 55.0)}


def regword(w):
    if w.startswith("(0)") or w.startswith("(a)") or "NOISE" in w and "LINEAR" not in w and "UNSETTLED" not in w:
        return "無い"
    if w.startswith("(b)") or w.startswith("(c)"):
        return "残る"
    return "定まらない"


def main(argv):
    from concurrent.futures import ProcessPoolExecutor
    model, outp = argv[0], argv[1]
    J._model(model)
    jobs = [(st, r, v, n, k, model) for st, (r, v) in SETS.items() for n in (128, 256) for k in range(4)]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "8"))) as ex:
        res = dict(ex.map(job, jobs))
    tab, rw = {}, {}
    for st, (r, v) in SETS.items():
        ok = all(res[(st, r, v, n, k)]["ok"] for n in (128, 256) for k in range(4))
        if not ok:
            tab[st] = None
            continue
        key = {(1 if st == "S1" else 2 if st == "S2" else st, r, v, n, k): res[(st, r, v, n, k)]
               for n in (128, 256) for k in range(4)}
        tab[st] = J.words({(x[0], x[1], x[2], x[3], x[4]): y for x, y in key.items()},
                          1 if st == "S1" else 2 if st == "S2" else st, r, v) if st in ("S1", "S2") else None
        if st not in ("S1", "S2"):
            # J.words reads dt0 by the set number; the path sets use dt0 = T/128 like sets 1-3
            tab[st] = J.words({(3, r, v, x[3], x[4]): y for x, y in key.items()}, 3, r, v)
        rw[st] = {reg: regword(tab[st][reg]["word"]) for reg in REG}
    R = {}
    s1 = rw.get("S1")
    R["S1"] = ("確かめられない" if s1 is None else
               "固定した粘度の場の粘性の段（SDIRK2）そのものは Δt 型を作らない" if s1[REG[0]] == s1[REG[1]] == "無い" else
               "粘性の段そのものが Δt 型を作る" if "残る" in (s1[REG[0]], s1[REG[1]]) else "書かない")
    s2 = rw.get("S2")
    R["S2"] = ("確かめられない" if s2 is None else
               "界面が動くこと（粘度の場の動き、または輸送の運ぶ値：分けない）が要る"
               if R["S1"].startswith("固定した") and "残る" in (s2[REG[0]], s2[REG[1]]) else "書かない")
    for st in ("Pa", "Pb", "Pc"):
        x = rw.get(st)
        R[st] = ("確かめられない" if x is None else "この時刻の替えで、軽い相の Δt 型が消える" if x[REG[1]] == "無い" else
                 "消えない" if x[REG[1]] == "残る" else "書かない")
    out = {"diagnosis": True, "model_commit": "1ed8bb85e3f39ef836eb00ac2eae45967feaf813", "table": tab,
           "region_words": rw, "readings": R}
    with open(outp, "w") as fh:
        json.dump(out, fh, ensure_ascii=False, default=float)
    print("stage=done", json.dumps(R, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
