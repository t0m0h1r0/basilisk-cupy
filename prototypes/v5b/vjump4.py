"""#180 G2b (B, F 12-02 08:35): 2 runs -- is the light interior's dt type a SPLITTING error (transport and viscosity
applied in turn, not commuting)? Reverse the order (viscosity -> transport) and compare the sign of the dt coefficient.
D's 1-D model (PR #470, 1ed8bb8), density ratio 1e3, viscosity ratio 55, U = 1, T = 0.25, dt0 = T/128, N = 128, 256
(D's (S3)). Fixed and pushed BEFORE the run. A diagnosis.
Forms (A's choice of the reversed step, recorded)
  O  D's P1b step as it is (the transport's rate acc inside the corrector's SDIRK2 stages).
  R  the viscosity first: SDIRK2 on the old configuration (m0, L0) over tau, no transport rate; then the P1b transport
     of that result (u~_b by the same rate-free half step (m0 - tau/2 L0) u~ = m0 u_v, u_new = m0 u_v / m2 - div F / m2).
Quantity: the dt coefficient FIELD a1 of design/checks/319_dt_coefficient.grid_word (N = 256, the light interior), and the
  projection rho = <a1_R, a1_O> / |a1_O|^2; recorded: |a1_O + a1_R| / (2 |a1_O|) (the average of the two orders).
Words (the light interior; NOISE separate: if either form's light interior is NOISE on both grids -> "床より小さい（判定しない）")
  rho in [-1.4, -0.7] -> "符号が逆（分け方の誤差の型と合う）"; rho in [0.7, 1.4] -> "符号は同じ（分け方の誤差の型ではない）";
  otherwise -> "どちらとも言えない". The type words of both forms recorded.
Prediction (B's reading, A's weak): "符号が逆".
"""

from __future__ import annotations

import json
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np  # noqa: E402

from prototypes.v5b import vjump as J  # noqa: E402

MUH, VR, RATIO, T = 2e-3, 55.0, 1e3, 0.25


def step_R(u, n, C, a, b, props):
    V = J.V
    h = 1.0 / n
    tau = C * h
    G0, G2 = V.setup(n, RATIO, C, a, b, *props), V.setup(n, RATIO, C, a + C * h, b + C * h, *props)
    m0, m2 = G0["mm"], G2["mm"]
    P = np.diag(m0) - V.GAM * tau * G0["L"]
    U1 = np.linalg.solve(P, m0 * u)
    k1 = (U1 - u) / (V.GAM * tau)
    uv = np.linalg.solve(P, m0 * (u + (1.0 - V.GAM) * tau * k1))
    ut = np.linalg.solve(np.diag(m0) - 0.5 * tau * G0["L"], m0 * uv)
    F = G0["out"] * V.carried(ut, G0, C, "KA")
    return m0 * uv / m2 - (F - np.roll(F, 1)) / m2


def job(arg):
    form, n, k, model = arg
    J._model(model)
    V = J.V
    props = (MUH, MUH / VR)
    steps = 128 * 2 ** k
    C = T * n / steps
    a, b = V.A0, V.B0
    if form == "O":
        _, r = V.run((n, RATIO, C, steps, props, "P1b", "mode"))
        return arg[:3], {"u": r["u"], "a": r["a"], "b": r["b"], "ok": r["ok"]}
    md = V.mode(RATIO, *props)
    u = V.HM.dual_average(lambda x: V.shape(x, a, md), n, RATIO, a, b)
    ok = True
    for _ in range(steps):
        u = step_R(u, n, C, a, b, props)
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
    jobs = [(f, n, k, model) for f in ("O", "R") for n in (128, 256) for k in range(4)]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "8"))) as ex:
        res = dict(ex.map(job, jobs))
    out = {"diagnosis": True, "model_commit": "1ed8bb85e3f39ef836eb00ac2eae45967feaf813"}
    if not all(r["ok"] for r in res.values()):
        out["word"] = "確かめられない（本が有限でない）"
    else:
        A1, types, noise = {}, {}, False
        for f in ("O", "R"):
            fields = {n: [res[(f, n, k)] for k in range(4)] for n in (128, 256)}
            types[f] = {}
            for reg in J.REG:
                sel = {n: V.regions(n, fields[n][0]["a"], fields[n][0]["b"])[reg] for n in (128, 256)}
                cf = [[x["u"][sel[n]] for x in fields[n]] for n in (128, 256)]
                fl = [V.DC.noise_floor(x[3], x[3]) for x in cf]
                cl = V.DC.classify(cf[0], cf[1], T / 128, floors=fl, kind="max")
                types[f][reg] = {"word": cl["word"], "s": cl.get("s"), "a256": cl["info"][1].get("a")}
                if reg == "軽い相の内部":
                    if cl.get("coarse") == "NOISE" and cl.get("fine") == "NOISE":
                        noise = True
                    _, a1, _ = V.DC.grid_word(cf[1], T / 128, fl[1], None, "max")
                    A1[f] = np.asarray(a1, float)
        rho = float(A1["R"] @ A1["O"] / (A1["O"] @ A1["O"]))
        avg = float(np.linalg.norm(A1["O"] + A1["R"]) / (2 * np.linalg.norm(A1["O"])))
        out.update(types=types, rho=rho, average_ratio=avg)
        out["word"] = ("床より小さい（判定しない）" if noise else
                       "符号が逆（分け方の誤差の型と合う）" if -1.4 <= rho <= -0.7 else
                       "符号は同じ（分け方の誤差の型ではない）" if 0.7 <= rho <= 1.4 else "どちらとも言えない")
    with open(outp, "w") as fh:
        json.dump(out, fh, ensure_ascii=False, default=float)
    print("stage=done", json.dumps({k: out.get(k) for k in ("word", "rho", "average_ratio")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
