"""#180 G2b (B 08:30, F 08:30): ONE diagnosis -- is the viscosity jump's dt type tied to the interface CROSSING grid
points (B's hypothesis: the time discretisation across a moving kink)? D's 1-D model (PR #470, 1ed8bb8), the form P1b,
density ratio 1e3, viscosity ratio 55 (the G2b case: light interior (b) in D's (S3)). Fixed and pushed BEFORE the run.
A's choices (recorded): the step is D's P1b step (180_v5b_time_form.s1_step) with the time step tau and the interface
speed U separate (C = U tau / h); the grid points are the multiples of h of the finer grid (N = 256), which contain the
coarser grid's.

Sets (N = 128, 256; four dt halving; the regions, floors and classify of D's (S3); max norm)
  1  a short interval: the interface moves 0.5 h_f (h_f = 1/256) at U = 1; dt0 = (0.5 h_f) / 8.
     1n  NO crossing: a, b start 0.25 h_f after a grid point;   1c  ONE crossing: a, b start 0.25 h_f before.
  2  U = 1, 2, 4 over T = 0.25 (crossings 64, 128, 256 per interface at N = 256), dt0 = T / 512 (C <= 0.5 at U = 4).
  3  a SMOOTH viscosity: mu(x) = 1 / (s / mu_H + (1 - s) / mu_L), s = the smooth indicator of the heavy layer
     0.5 (tanh(d_a / w) - tanh(d_b / w)) with the physical width w = 1/64 (2 cells at N = 128, 4 at 256), U = 1, T = 0.25,
     dt0 = T / 128 (D's (S3)).
Region word: (0), (a) -> "無い"; (b), (c) -> "残る"; NOISE on both grids -> "床より小さい" (NOT counted as 無い);
  otherwise "定まらない". The reading uses the light interior.
Readings
  1  1n 無い and 1c 残る -> "通過が要る"; both 残る -> "通過がなくても出る"; otherwise -> "書かない" (the words of 1n, 1c written).
  2  a(U) = the light interior's dt coefficient at N = 256: a(2)/a(1) in [1.5, 2.5] and a(4)/a(1) in [3, 5] ->
     "Δt の係数は通過の回数に比例する"; both ratios in [0.7, 1.4] -> "Δt の係数は通過の回数に依らない"; otherwise "どちらとも言えない".
  3  無い -> "なめらかな粘度では Δt 型が出ない"; 残る -> "なめらかな粘度でも出る"; otherwise "書かない".
  All three: 1 "通過が要る", 2 "比例する", 3 "出ない" -> "3 つとも『通過』と合う"; otherwise "合わない（<sets>）".
Predictions (A's, weak, after B's hypothesis and vjump2's S1 / S2): 1 通過が要る; 2 比例する; 3 出ない.
"""

from __future__ import annotations

import json
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np  # noqa: E402

from prototypes.v5b import vjump as J  # noqa: E402

MUH, VR, RATIO = 2e-3, 55.0, 1e3
HF = 1.0 / 256
W = 1.0 / 64


def _smooth_L(n, a, b, props):
    """The viscous matrix of setup with mu from the smooth indicator (set 3)."""
    h = 1.0 / n
    x = (np.arange(n + 1) + 0.5) * h                        # mu per cell interval [i h, (i + 1) h] as setup's
    da = np.mod(x - a + 0.5, 1.0) - 0.5
    db = np.mod(x - b + 0.5, 1.0) - 0.5
    s = 0.5 * (np.tanh(da / W) - np.tanh(db / W))
    s = np.clip(s, 0.0, 1.0)
    mu = 1.0 / (s / props[0] + (1.0 - s) / props[1])
    d = np.arange(n)
    L = np.zeros((n, n))
    L[d, d] = -(mu[1:] + mu[:-1]) / h
    L[d, (d + 1) % n] += mu[1:] / h
    L[d, (d - 1) % n] += mu[:-1] / h
    return L


def step(u, n, tau, U, a, b, props, smooth=False):
    V = J.V
    h = 1.0 / n
    C = U * tau / h
    G0, G2 = V.setup(n, RATIO, C, a, b, *props), V.setup(n, RATIO, C, a + C * h, b + C * h, *props)
    L0 = _smooth_L(n, a, b, props) if smooth else G0["L"]
    L2 = _smooth_L(n, a + C * h, b + C * h, props) if smooth else G2["L"]
    m0, m2 = G0["mm"], G2["mm"]
    ut = np.linalg.solve(np.diag(m0) - 0.5 * tau * L0, m0 * u)
    F = G0["out"] * V.carried(ut, G0, C, "KA")
    us = m0 * u / m2 - (F - np.roll(F, 1)) / m2
    acc = (us - u) / tau
    P2 = np.diag(m2) - V.GAM * tau * L2
    U1 = np.linalg.solve(P2, m2 * (u + V.GAM * tau * acc))
    k1 = (U1 - u) / (V.GAM * tau)
    return np.linalg.solve(P2, m2 * (u + (1.0 - V.GAM) * tau * k1 + V.GAM * tau * acc)), a + C * h, b + C * h


def cases():
    out = {}
    Ts = 0.5 * HF
    out["1n"] = dict(a0=0.25 + 0.25 * HF, b0=0.625 + 0.25 * HF, T=Ts, dt0=Ts / 8, U=1.0, smooth=False)
    out["1c"] = dict(a0=0.25 - 0.25 * HF, b0=0.625 - 0.25 * HF, T=Ts, dt0=Ts / 8, U=1.0, smooth=False)
    for U in (1.0, 2.0, 4.0):
        out["2_U%g" % U] = dict(a0=0.25, b0=0.625, T=0.25, dt0=0.25 / 512, U=U, smooth=False)
    out["3"] = dict(a0=0.25, b0=0.625, T=0.25, dt0=0.25 / 128, U=1.0, smooth=True)
    return out


def job(arg):
    name, n, k, model = arg
    J._model(model)
    V = J.V
    c = cases()[name]
    props = (MUH, MUH / VR)
    steps = int(round(c["T"] / c["dt0"])) * 2 ** k
    tau = c["T"] / steps
    a, b = c["a0"], c["b0"]
    md = V.mode(RATIO, *props)
    u = V.HM.dual_average(lambda x: V.shape(x, a, md), n, RATIO, a, b)
    ok = True
    for _ in range(steps):
        u, a, b = step(u, n, tau, c["U"], a, b, props, c["smooth"])
        if not np.isfinite(u).all():
            ok = False
            break
    return (name, n, k), {"u": u, "a": a, "b": b, "ok": ok}


def regword(c):
    w = c["word"]
    if w.startswith("(0)") or w.startswith("(a)"):
        return "無い"
    if w.startswith("(b)") or w.startswith("(c)"):
        return "残る"
    if c.get("coarse") == "NOISE" and c.get("fine") == "NOISE":
        return "床より小さい"
    return "定まらない"


def words(res, name):
    V = J.V
    c = cases()[name]
    fields = {n: [res[(name, n, k)] for k in range(4)] for n in (128, 256)}
    if not all(f["ok"] for n in fields for f in fields[n]):
        return None
    out = {}
    for reg in J.REG:
        sel = {n: V.regions(n, fields[n][0]["a"], fields[n][0]["b"])[reg] for n in (128, 256)}
        cf = [[f["u"][sel[n]] for f in fields[n]] for n in (128, 256)]
        fl = [V.DC.noise_floor(x[3], x[3]) for x in cf]
        cl = V.DC.classify(cf[0], cf[1], c["dt0"], floors=fl, kind="max")
        out[reg] = {"word": cl["word"], "s": cl.get("s"), "a256": cl["info"][1].get("a"), "rw": regword(cl)}
    return out


def main(argv):
    from concurrent.futures import ProcessPoolExecutor
    model, outp = argv[0], argv[1]
    J._model(model)
    jobs = [(name, n, k, model) for name in cases() for n in (128, 256) for k in range(4)]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "8"))) as ex:
        res = dict(ex.map(job, jobs))
    T = {name: words(res, name) for name in cases()}
    L = "軽い相の内部"
    R = {}
    if T["1n"] is None or T["1c"] is None:
        R["1"] = "確かめられない"
    else:
        n_, c_ = T["1n"][L]["rw"], T["1c"][L]["rw"]
        R["1"] = ("通過が要る" if n_ == "無い" and c_ == "残る" else "通過がなくても出る" if n_ == c_ == "残る" else
                  "書かない（1n：%s、1c：%s）" % (n_, c_))
    if any(T["2_U%g" % U] is None for U in (1.0, 2.0, 4.0)):
        R["2"] = "確かめられない"
    else:
        a1, a2, a4 = (T["2_U%g" % U][L]["a256"] for U in (1.0, 2.0, 4.0))
        r2, r4 = a2 / a1, a4 / a1
        R["2"] = ("Δt の係数は通過の回数に比例する" if 1.5 <= r2 <= 2.5 and 3 <= r4 <= 5 else
                  "Δt の係数は通過の回数に依らない" if 0.7 <= r2 <= 1.4 and 0.7 <= r4 <= 1.4 else "どちらとも言えない")
        R["2_ratios"] = [r2, r4]
    if T["3"] is None:
        R["3"] = "確かめられない"
    else:
        w = T["3"][L]["rw"]
        R["3"] = ("なめらかな粘度では Δt 型が出ない" if w == "無い" else "なめらかな粘度でも出る" if w == "残る" else
                  "書かない（%s）" % w)
    miss = [s for s, ok in (("1", R["1"] == "通過が要る"), ("2", R["2"].endswith("比例する")),
                            ("3", R["3"].endswith("出ない"))) if not ok]
    R["all"] = "3 つとも『通過』と合う" if not miss else "合わない（%s）" % "・".join(miss)
    out = {"diagnosis": True, "model_commit": "1ed8bb85e3f39ef836eb00ac2eae45967feaf813", "table": T, "readings": R}
    with open(outp, "w") as fh:
        json.dump(out, fh, ensure_ascii=False, default=float)
    print("stage=done", json.dumps(R, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
