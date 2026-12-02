"""#180 G2a (B, F 12-02 10:10): the LAST split -- the single-phase T1, path (ii) (nu = 0, no force; grid3.S1Box, K-A
= P1b there), each stage input replaced ONE at a time by the exact solution (y0._tg: the carried Taylor-Green's face
averages), and the dt coefficient a read. Only the reading table is fixed before the run (no prediction: B / F).
Replacements (A's mapping to grid3.S1Box.step, recorded):
  carry_vel  the transport's carrying face velocities (now the predictor's solution Uh, Vh) := exact at t^{n+1/2}
  carried    the carried values in the transport and the rate's base: us := T(exact(t^n)), au := (us - exact(t^n)) / dt
  U1         the first correction's PROJECTED velocity U1 := exact at t^n + gamma dt (the stage time). Replacing the step's
             end state by exact(t^{n+1}) would zero the error every step and measure nothing: this is A's reading of
             "射影の後の速度" (B / F) as the projected stage output.
  extrap     (only if carry_vel lowers a by 10x or more) the carrying velocity := 3/2 u^n - 1/2 u^{n-1} (the first step
             u^n).
Runs: N = 128, dt = T/64 / 2^k (k = 0..3), K-A, each replacement 4 runs. The base: V-5b's T1 K-A path (ii) N = 128 fields
(the fixed formal runs, docs/figures/v5b_p1b.json: (b), a = 2.51), read the same way.
Quantity: a = design/checks/319_dt_coefficient.grid_word's info["a"] (N = 128, max norm), with its word (QUADRATIC,
LINEAR, NOISE, UNSETTLED); the floor ROUND |u3| (no tight run).
Reading (fixed): a replacement with a <= a_base / 10 and a word other than NOISE / UNSETTLED -> "源（その入力が Δt の 1 次を
持ち込む）"; otherwise "源ではない" (NOISE / UNSETTLED -> "源ではない（下がったに数えない）"). If no replacement is a source ->
"どれでも下がらない：測り方を疑う段（F から B へ）".
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

T, U = 0.25, (0.5, 0.3)
N = 128


def run(dt, var):
    from prototypes.mac_v3.grid3 import GAMMA, Grid3, S1Box, advect_rate3
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.y0 import _tg
    with default_ka():
        g = Grid3(N, True, True, rho=(1.0, 1.0))
        I = S1Box(g, tol=1e-12, uref=1.0)
    S, Tr = I.S, I.T
    kw = dict(uref=1.0)
    u, v = _tg(N, 0.0, 0.0, U)
    f = np.ones((N, N))
    prev = None
    for s_ in range(int(round(T / dt))):
        t = s_ * dt
        acu, acv = advect_rate3(g, f, u, v, carry="KA")
        Uh, Vh, _ = S.solve(u + 0.5 * dt * acu, v + 0.5 * dt * acv, f, 0.5 * dt, None, None, **kw)
        if var == "carry_vel":
            Uh, Vh = _tg(N, t + 0.5 * dt, 0.0, U)
        elif var == "extrap":
            Uh, Vh = (u, v) if prev is None else (1.5 * u - 0.5 * prev[0], 1.5 * v - 0.5 * prev[1])
        if var == "carried":
            ue, ve = _tg(N, t, 0.0, U)
            f1, us, vs = Tr.step(f, ue, ve, Uh, Vh, dt)
            au, av = (us - ue) / dt, (vs - ve) / dt
        else:
            f1, us, vs = Tr.step(f, u, v, Uh, Vh, dt)
            au, av = (us - u) / dt, (vs - v) / dt
        gd = GAMMA * dt
        U1, V1, _ = S.solve(u + gd * au, v + gd * av, f1, gd, None, None, **kw)
        if var == "U1":
            U1, V1 = _tg(N, t + gd, 0.0, U)
        k1u, k1v = (U1 - u) / gd, (V1 - v) / gd
        U2, V2, _ = S.solve(u + (1 - GAMMA) * dt * k1u + gd * au, v + (1 - GAMMA) * dt * k1v + gd * av, f1, gd,
                            None, None, **kw)
        prev = (u, v)
        f, u, v = f1, U2, V2
    return np.concatenate([u.ravel(), v.ravel()])


def job(a):
    var, k = a
    r = run(T / 64 / 2 ** k, var)
    print("run=%s k%d" % (var, k), flush=True)
    return a, r


def main(argv):
    import importlib.util
    from concurrent.futures import ProcessPoolExecutor
    base_dir, out = argv[0], argv[1]
    vars_ = argv[2].split(",")
    spec = importlib.util.spec_from_file_location("dc", os.path.join("design", "checks", "319_dt_coefficient.py"))
    DC = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(DC)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "8"))) as ex:
        F = dict(ex.map(job, [(v, k) for v in vars_ for k in range(4)]))
    base = []
    for k in range(4):
        z = np.load(os.path.join(base_dir, "T1_KA_ii_n%d_k%d_tol1e-12.npz" % (N, k)))
        base.append(np.concatenate([z["u"].ravel(), z["v"].ravel()]))

    def read(fields):
        w, _, info = DC.grid_word(fields, T / 64, DC.noise_floor(fields[3], fields[3]), None, "max")
        return w, info["a"]
    wb, ab = read(base)
    res = {"diagnosis": True, "base": {"word": wb, "a": ab}}
    src = []
    for v in vars_:
        w, a = read([F[(v, k)] for k in range(4)])
        is_src = (a <= ab / 10) and w not in ("NOISE", "UNSETTLED")
        res[v] = {"word": w, "a": a, "ratio": a / ab,
                  "reading": "源（その入力が Δt の 1 次を持ち込む）" if is_src else
                  ("源ではない（下がったに数えない）" if w in ("NOISE", "UNSETTLED") else "源ではない")}
        if is_src:
            src.append(v)
    res["overall"] = ("源：" + "・".join(src)) if src else "どれでも下がらない：測り方を疑う段（F から B へ）"
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float)
    print("stage=done", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
